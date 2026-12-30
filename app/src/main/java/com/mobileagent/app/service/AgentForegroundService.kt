
package com.mobileagent.app.service

import android.app.Notification
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import com.mobileagent.app.MobileAgentApp
import com.mobileagent.app.R
import com.mobileagent.app.agent.AgentEventBus
import com.mobileagent.app.agent.AgentLoop
import com.mobileagent.app.agent.StepResult
import com.mobileagent.app.api.*
import com.mobileagent.app.controller.AccessibilityController
import com.mobileagent.app.controller.ScreenCaptureManager
import com.mobileagent.app.data.PreferencesManager
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class AgentForegroundService : Service() {

    companion object {
        const val ACTION_START = "com.mobileagent.ACTION_START"
        const val ACTION_STOP = "com.mobileagent.ACTION_STOP"
        const val EXTRA_INSTRUCTION = "instruction"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"

        private const val TAG = "AgentService"

        var currentLoop: AgentLoop? = null
            private set
    }

    private val serviceScope =
        CoroutineScope(Dispatchers.Main.immediate + SupervisorJob())

    // Cleanup runs independently because serviceScope is cancelled at shutdown.
    private val cleanupScope =
        CoroutineScope(SupervisorJob() + Dispatchers.IO)

    // Startup and cleanup must never manipulate resources concurrently.
    private val lifecycleMutex = Mutex()

    private val cleanupLock = Any()

    @Volatile
    private var stopping = false

    @Volatile
    private var cleanupComplete = false

    private var startRequested = false
    private var cleanupJob: Job? = null

    private var screenCaptureManager: ScreenCaptureManager? = null
    private var mediaProjection: MediaProjection? = null
    private var floatingWindow: FloatingWindowManager? = null
    private var localVlmClient: LocalVlmClient? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(
        intent: Intent?,
        flags: Int,
        startId: Int
    ): Int {
        when (intent?.action) {
            ACTION_START -> handleStart(intent)

            ACTION_STOP -> {
                Log.i(TAG, "ACTION_STOP received")
                beginCleanup()
            }
        }

        return START_NOT_STICKY
    }

    private fun handleStart(intent: Intent) {
        synchronized(cleanupLock) {
            if (stopping || cleanupComplete || startRequested) {
                Log.w(TAG, "Ignoring duplicate or late ACTION_START")
                return
            }
            startRequested = true
        }

        val instruction =
            intent.getStringExtra(EXTRA_INSTRUCTION)

        if (instruction.isNullOrBlank()) {
            reportErrorAndCleanup("Missing agent instruction")
            return
        }

        val resultCode =
            intent.getIntExtra(EXTRA_RESULT_CODE, 0)

        @Suppress("DEPRECATION")
        val resultData =
            intent.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)

        if (resultData == null) {
            reportErrorAndCleanup("MediaProjection not authorized")
            return
        }

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(
                    1,
                    createNotification(),
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                )
            } else {
                startForeground(1, createNotification())
            }

            val manager =
                getSystemService(MEDIA_PROJECTION_SERVICE)
                    as MediaProjectionManager

            mediaProjection =
                manager.getMediaProjection(resultCode, resultData)

            Log.i(TAG, "DIAG MEDIA_PROJECTION_INITIALIZED")

            if (android.provider.Settings.canDrawOverlays(this)) {
                floatingWindow = FloatingWindowManager(this).apply {
                    onDismissRequest = {
                        beginCleanup()
                    }
                }

                floatingWindow?.show()
            }
        } catch (e: Exception) {
            Log.e(TAG, "Service initialization failed", e)
            reportErrorAndCleanup("Init failed: ${e.message}")
            return
        }

        serviceScope.launch {
            try {
                delay(3000)
                currentCoroutineContext().ensureActive()

                lifecycleMutex.withLock {
                    if (stopping || cleanupComplete) {
                        return@withLock
                    }

                    startAgentLoop(instruction)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Agent startup failed", e)
                reportErrorAndCleanup("Error: ${e.message}")
            }
        }
    }

    /**
     * Starts the agent while lifecycleMutex is held.
     * This method must not call beginCleanup() itself.
     */
    private suspend fun startAgentLoop(instruction: String) {
        currentCoroutineContext().ensureActive()

        Log.i(TAG, "DIAG AGENT_INITIALIZATION_START")

        val projection = mediaProjection
            ?: error("MediaProjection not available")

        val captureManager = ScreenCaptureManager(this)
        captureManager.initialize(projection)
        screenCaptureManager = captureManager

        currentCoroutineContext().ensureActive()

        val prefs = PreferencesManager(this)
        val settings = prefs.settingsFlow.first()

        currentCoroutineContext().ensureActive()

        val apiConfig = ApiConfig(
            provider = settings.provider,
            endpoint = settings.endpoint,
            apiKey = settings.apiKey,
            model = settings.model,
            coordType = settings.coordType,
            maxSteps = settings.maxSteps,
            enableNotetaker = settings.enableNotetaker,
            agentMode = settings.agentMode,
            localModelId = settings.localModelId
        )

        val configError = when (apiConfig.provider) {
            "local" -> {
                if (!com.mobileagent.app.data.ModelDownloadManager
                        .isReady(this, apiConfig.localModelId)
                ) {
                    "请先在设置中下载所选模型 / Download the selected model in Settings."
                } else {
                    null
                }
            }

            else -> {
                if (
                    apiConfig.endpoint.isBlank() ||
                    apiConfig.apiKey.isBlank()
                ) {
                    "API not configured. Go to Settings."
                } else {
                    null
                }
            }
        }

        if (configError != null) {
            throw IllegalStateException(configError)
        }

        currentCoroutineContext().ensureActive()

        val apiClient: VlmApiClient = when (apiConfig.provider) {
            "anthropic" -> AnthropicClient(apiConfig)

            "local" -> {
                LocalVlmClient(
                    apiConfig,
                    applicationContext
                ).also {
                    localVlmClient = it
                }
            }

            else -> OpenAiCompatibleClient(apiConfig)
        }

        currentCoroutineContext().ensureActive()

        val controller =
            AccessibilityController(this, captureManager)

        if (!AgentAccessibilityService.isRunning()) {
            throw IllegalStateException(
                "Accessibility Service not enabled. Go to Permissions."
            )
        }

        val loop = AgentLoop(
            controller,
            apiClient,
            apiConfig
        )

        currentLoop = loop

        serviceScope.launch {
            loop.stepResults.collect { result ->
                AgentEventBus.post(result)

                floatingWindow?.update(
                    result.step,
                    result.phase,
                    result.message
                )
            }
        }

        currentCoroutineContext().ensureActive()

        Log.i(TAG, "DIAG AGENT_LOOP_START")

        loop.start(instruction, serviceScope)

        Log.i(TAG, "DIAG AGENT_INITIALIZATION_COMPLETE")
    }

    /**
     * Reports an error before requesting cleanup.
     */
    private fun reportErrorAndCleanup(message: String) {
        serviceScope.launch {
            try {
                AgentEventBus.post(
                    StepResult(
                        -1,
                        "error",
                        message
                    )
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to post error event", e)
            } finally {
                beginCleanup()
            }
        }
    }

    /**
     * Idempotent shutdown entry point.
     *
     * The independent cleanupScope survives cancellation of serviceScope.
     */
    private fun beginCleanup() {
        synchronized(cleanupLock) {
            if (cleanupComplete) {
                stopSelf()
                return
            }

            if (cleanupJob?.isActive == true) {
                Log.i(TAG, "Cleanup already running")
                return
            }

            stopping = true

            // Cancels startup, event collection and the AgentLoop child job.
            serviceScope.cancel()

            cleanupJob = cleanupScope.launch {
                performCleanup()
            }
        }
    }

    /**
     * Resource destruction is serialized against startup.
     */
    private suspend fun performCleanup() {
        Log.i(TAG, "DIAG SERVICE_CLEANUP_START")

        lifecycleMutex.withLock {
            val loop = currentLoop

            // 1. Wait until AgentLoop has fully exited.
            try {
                if (loop != null) {
                    Log.i(TAG, "DIAG LOOP_STOP_AND_JOIN_START")

                    loop.stopAndJoin()

                    Log.i(TAG, "DIAG LOOP_STOP_AND_JOIN_END")
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error stopping agent loop", e)
            } finally {
                synchronized(AgentForegroundService::class.java) {
                    if (currentLoop === loop) {
                        currentLoop = null
                    }
                }
            }

            // 2. Only free the native engine after the loop has exited.
            try {
                Log.i(TAG, "DIAG LOCAL_VLM_CLOSE_START")

                localVlmClient?.close()
                localVlmClient = null

                Log.i(TAG, "DIAG LOCAL_VLM_CLOSE_END")
            } catch (e: Exception) {
                Log.e(TAG, "Error closing local VLM client", e)
            }

            // 3. Release screen capture resources.
            // ScreenCaptureManager.release() also stops its MediaProjection.
            val capture = screenCaptureManager
            screenCaptureManager = null

            try {
                if (capture != null) {
                    capture.release()
                } else {
                    mediaProjection?.stop()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error releasing screen capture", e)
            } finally {
                mediaProjection = null
            }

            // 4. Dismiss floating window on the main thread.
            try {
                val window = floatingWindow
                floatingWindow = null

                withContext(Dispatchers.Main.immediate) {
                    window?.dismiss()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error dismissing floating window", e)
            }
        }

        withContext(Dispatchers.Main.immediate) {
            try {
                stopForeground(STOP_FOREGROUND_REMOVE)
            } catch (e: Exception) {
                Log.e(TAG, "Error stopping foreground", e)
            }

            synchronized(cleanupLock) {
                cleanupComplete = true
            }

            Log.i(TAG, "DIAG SERVICE_CLEANUP_COMPLETE")

            stopSelf()
        }
    }

    private fun createNotification(): Notification {
        return NotificationCompat.Builder(
            this,
            MobileAgentApp.CHANNEL_ID
        )
            .setContentTitle("MobileAgent")
            .setContentText("Agent is running…")
            .setSmallIcon(R.drawable.ic_notification)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        Log.i(TAG, "DIAG SERVICE_ON_DESTROY")

        // Best-effort fallback. Android may terminate the process before
        // asynchronous cleanup finishes, so normal shutdown should use ACTION_STOP.
        if (!cleanupComplete) {
            beginCleanup()
        }

        serviceScope.cancel()

        super.onDestroy()
    }
}
