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
        CoroutineScope(Dispatchers.Main + SupervisorJob())

    private var screenCaptureManager: ScreenCaptureManager? = null
    private var mediaProjection: MediaProjection? = null
    private var floatingWindow: FloatingWindowManager? = null
    private var localVlmClient: LocalVlmClient? = null

    private var cleanupJob: Job? = null
    @Volatile
    private var cleanupComplete = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(
        intent: Intent?,
        flags: Int,
        startId: Int
    ): Int {
        when (intent?.action) {
            ACTION_START -> {
                if (cleanupJob?.isActive == true || cleanupComplete) {
                    Log.w(TAG, "Ignoring ACTION_START during cleanup")
                    return START_NOT_STICKY
                }

                Log.d(TAG, "ACTION_START received")

                val instruction =
                    intent.getStringExtra(EXTRA_INSTRUCTION)
                        ?: return START_NOT_STICKY

                val resultCode =
                    intent.getIntExtra(EXTRA_RESULT_CODE, 0)

                @Suppress("DEPRECATION")
                val resultData =
                    intent.getParcelableExtra<Intent>(EXTRA_RESULT_DATA)

                Log.d(
                    TAG,
                    "instruction=$instruction, resultCode=$resultCode, resultData=$resultData"
                )

                if (resultData == null) {
                    Log.e(TAG, "No MediaProjection result data")

                    serviceScope.launch {
                        AgentEventBus.post(
                            StepResult(
                                -1,
                                "error",
                                "MediaProjection not authorized"
                            )
                        )
                        stopSelf()
                    }

                    return START_NOT_STICKY
                }

                try {
                    if (
                        Build.VERSION.SDK_INT >=
                        Build.VERSION_CODES.UPSIDE_DOWN_CAKE
                    ) {
                        startForeground(
                            1,
                            createNotification(),
                            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
                        )
                    } else {
                        startForeground(1, createNotification())
                    }

                    val mpManager =
                        getSystemService(MEDIA_PROJECTION_SERVICE)
                                as MediaProjectionManager

                    mediaProjection =
                        mpManager.getMediaProjection(resultCode, resultData)

                    Log.d(TAG, "MediaProjection initialized")
                } catch (e: Exception) {
                    Log.e(TAG, "Failed to initialize service", e)

                    serviceScope.launch {
                        AgentEventBus.post(
                            StepResult(
                                -1,
                                "error",
                                "Init failed: ${e.message}"
                            )
                        )
                        stopSelf()
                    }

                    return START_NOT_STICKY
                }

                if (android.provider.Settings.canDrawOverlays(this)) {
                    floatingWindow = FloatingWindowManager(this).apply {
                        onDismissRequest = {
                            serviceScope.launch {
                                beginCleanup()
                            }
                        }
                    }

                    floatingWindow?.show()
                }

                serviceScope.launch {
                    try {
                        delay(3000)

                        currentCoroutineContext().ensureActive()

                        if (cleanupJob?.isActive != true) {
                            startAgentLoop(instruction)
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Log.e(TAG, "Delayed agent start failed", e)
                        beginCleanup()
                    }
                }
            }

            ACTION_STOP -> {
                Log.i(TAG, "ACTION_STOP received")

                serviceScope.launch {
                    beginCleanup()
                }
            }
        }

        return START_NOT_STICKY
    }

    /**
     * All normal shutdown paths go through this method.
     *
     * The agent loop must finish before the local native model is freed.
     */
    private suspend fun beginCleanup() {
        if (cleanupComplete) {
            stopSelf()
            return
        }

        if (cleanupJob?.isActive == true) {
            Log.i(TAG, "Cleanup already running")
            return
        }

        cleanupJob = serviceScope.launch {
            Log.i(TAG, "DIAG SERVICE_CLEANUP_START")

            val loop = currentLoop

            try {
                // 1. Cancel the agent loop and wait for its coroutine.
                if (loop != null) {
                    Log.i(TAG, "DIAG LOOP_STOP_AND_JOIN_START")

                    loop.stopAndJoin()

                    Log.i(TAG, "DIAG LOOP_STOP_AND_JOIN_END")
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error while stopping agent loop", e)
            } finally {
                if (currentLoop === loop) {
                    currentLoop = null
                }
            }

            // 2. Only now is it safe to close the local VLM client.
            try {
                Log.i(TAG, "DIAG LOCAL_VLM_CLOSE_START")

                localVlmClient?.close()
                localVlmClient = null

                Log.i(TAG, "DIAG LOCAL_VLM_CLOSE_END")
            } catch (e: Exception) {
                Log.e(TAG, "Error closing local VLM client", e)
            }

            // 3. Release screen capture resources after the loop has stopped.
            try {
                screenCaptureManager?.release()
            } catch (e: Exception) {
                Log.e(TAG, "Error releasing screen capture", e)
            } finally {
                screenCaptureManager = null
            }

            try {
                mediaProjection?.stop()
            } catch (e: Exception) {
                Log.e(TAG, "Error stopping MediaProjection", e)
            } finally {
                mediaProjection = null
            }

            try {
                val window = floatingWindow
                floatingWindow = null
                window?.dismiss()
            } catch (e: Exception) {
                Log.e(TAG, "Error dismissing floating window", e)
            }

            stopForeground(STOP_FOREGROUND_REMOVE)

            cleanupComplete = true

            Log.i(TAG, "DIAG SERVICE_CLEANUP_COMPLETE")

            stopSelf()
        }
    }

    private suspend fun startAgentLoop(instruction: String) {
        try {
            Log.d(TAG, "startAgentLoop: instruction=$instruction")

            val projection = mediaProjection

            if (projection == null) {
                Log.e(TAG, "MediaProjection is null")

                AgentEventBus.post(
                    StepResult(
                        -1,
                        "error",
                        "MediaProjection not available"
                    )
                )

                beginCleanup()
                return
            }

            screenCaptureManager =
                ScreenCaptureManager(this).also {
                    it.initialize(projection)
                }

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
                    if (
                        !com.mobileagent.app.data.ModelDownloadManager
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
                AgentEventBus.post(
                    StepResult(-1, "error", configError)
                )
                beginCleanup()
                return
            }

            val apiClient: VlmApiClient = when (apiConfig.provider) {
                "anthropic" -> AnthropicClient(apiConfig)

                "local" -> LocalVlmClient(
                    apiConfig,
                    applicationContext
                ).also {
                    localVlmClient = it
                }

                else -> OpenAiCompatibleClient(apiConfig)
            }

            currentCoroutineContext().ensureActive()

            val captureManager = screenCaptureManager
                ?: error("ScreenCaptureManager unavailable")

            val controller =
                AccessibilityController(this, captureManager)

            if (!AgentAccessibilityService.isRunning()) {
                AgentEventBus.post(
                    StepResult(
                        -1,
                        "error",
                        "Accessibility Service not enabled. Go to Permissions."
                    )
                )

                beginCleanup()
                return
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

                    // Do not clear currentLoop here.
                    // Cleanup needs its reference to call stopAndJoin().
                }
            }

            Log.i(TAG, "DIAG AGENT_LOOP_START")

            loop.start(instruction, serviceScope)

        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Failed to start agent loop", e)

            AgentEventBus.post(
                StepResult(
                    -1,
                    "error",
                    "Error: ${e.message}"
                )
            )

            beginCleanup()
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

        if (cleanupComplete) {
            serviceScope.cancel()
        } else {
            // Unexpected destruction: do not free the native engine
            // while the agent loop may still be inside JNI inference.
            val loop = currentLoop
            val client = localVlmClient
            val capture = screenCaptureManager
            val projection = mediaProjection
            val window = floatingWindow

            currentLoop = null
            localVlmClient = null
            screenCaptureManager = null
            mediaProjection = null
            floatingWindow = null

            CoroutineScope(SupervisorJob() + Dispatchers.IO).launch {
                try {
                    loop?.stopAndJoin()
                } catch (e: Exception) {
                    Log.e(TAG, "Emergency loop shutdown failed", e)
                }

                try {
                    client?.close()
                } catch (e: Exception) {
                    Log.e(TAG, "Emergency VLM cleanup failed", e)
                }

                try {
                    capture?.release()
                } catch (e: Exception) {
                    Log.e(TAG, "Emergency capture cleanup failed", e)
                }

                try {
                    projection?.stop()
                } catch (e: Exception) {
                    Log.e(TAG, "Emergency projection cleanup failed", e)
                }

                try {
                    window?.dismiss()
                } catch (e: Exception) {
                    Log.e(TAG, "Emergency window cleanup failed", e)
                }
            }

            serviceScope.cancel()
        }

        super.onDestroy()
    }
}
