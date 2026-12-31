package com.mobileagent.app.api

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.mobileagent.app.data.ModelDownloadManager
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * On-device VLM client — runs fully on the phone via llama.cpp + libmtmd.
 */
class LocalVlmClient(
    private val config: ApiConfig,
    private val context: Context
) : VlmApiClient {

    private val engine = LlamaVlmEngine()
    private val mutex = Mutex()

    @Volatile
    private var ready = false

    @Volatile
    private var closed = false

    private val appContext = context.applicationContext

    /**
     * Write diagnostic records to Logcat and independently to
     * internal and app-specific external storage.
     */
    private fun diag(message: String, error: Throwable? = null) {
        if (error == null) {
            Log.i(TAG, message)
        } else {
            Log.e(TAG, message, error)
        }

        synchronized(fileLock) {
            val timestamp = SimpleDateFormat(
                "yyyy-MM-dd HH:mm:ss.SSS",
                Locale.US
            ).format(Date())

            var successCount = 0

            fun writeToDirectory(label: String, dir: File) {
                try {
                    if (!dir.exists() && !dir.mkdirs()) {
                        throw IllegalStateException(
                            "Cannot create directory: ${dir.absolutePath}"
                        )
                    }

                    if (!dir.isDirectory) {
                        throw IllegalStateException(
                            "Path is not a directory: ${dir.absolutePath}"
                        )
                    }

                    val file = File(dir, LOG_FILE_NAME)

                    FileOutputStream(file, true).bufferedWriter(
                        Charsets.UTF_8
                    ).use { writer ->
                        writer.append(timestamp)
                        writer.append(" | elapsed=")
                        writer.append(
                            SystemClock.elapsedRealtime().toString()
                        )
                        writer.append(" | target=")
                        writer.append(label)
                        writer.append(" | ")
                        writer.append(message)
                        writer.newLine()

                        if (error != null) {
                            writer.append(
                                Log.getStackTraceString(error)
                            )
                            writer.newLine()
                        }

                        writer.flush()
                    }

                    successCount++

                    Log.i(
                        TAG,
                        "DIAG FILE_WRITE_OK target=$label " +
                            "path=${file.absolutePath}"
                    )
                } catch (e: Exception) {
                    Log.e(
                        TAG,
                        "DIAG FILE_WRITE_FAILED target=$label " +
                            "error=${e.message}",
                        e
                    )
                }
            }

            writeToDirectory(
                "internal",
                File(appContext.filesDir, "diagnostics")
            )

            val externalDir =
                appContext.getExternalFilesDir("diagnostics")

            if (externalDir != null) {
                writeToDirectory("external", externalDir)
            } else {
                Log.e(
                    TAG,
                    "DIAG EXTERNAL_DIR_UNAVAILABLE"
                )
            }

            if (successCount == 0) {
                Log.e(
                    TAG,
                    "DIAG ALL_FILE_WRITES_FAILED"
                )
            }
        }
    }

    /**
     * Must only be called while mutex is held.
     */
    private fun ensureEngine(): Boolean {
        if (closed) {
            diag("DIAG ENGINE_LOAD_REJECTED client_closed")
            return false
        }

        if (ready) return true

        val start = SystemClock.elapsedRealtime()
        diag("DIAG ENGINE_LOAD_START")

        val entry = ModelManifest.findById(config.localModelId)
        if (entry == null) {
            diag(
                "DIAG ENGINE_LOAD_FAILED unknown local model id: " +
                    config.localModelId
            )
            return false
        }

        val dir = ModelDownloadManager.modelsDir(context)
        val base = File(dir, entry.base.fileName)
        val mmproj = File(dir, entry.mmproj.fileName)

        if (!base.exists() || !mmproj.exists()) {
            diag(
                "DIAG ENGINE_LOAD_FAILED model files missing " +
                    "base=${base.exists()} mmproj=${mmproj.exists()}"
            )
            return false
        }

        diag("DIAG MODEL_FILES_OK")

                        ready = engine.load(
            base.absolutePath,
            mmproj.absolutePath,
            appContext.applicationInfo.nativeLibraryDir,
            threadCount(),
            N_CTX
        )

        val elapsed = SystemClock.elapsedRealtime() - start
        diag("DIAG ENGINE_LOAD_END success=$ready elapsed=${elapsed}ms")

        if (!ready) {
            diag("DIAG ENGINE_LOAD_FAILED native engine failed: ${entry.id}")
        }

        return ready
    }

    /**
     * Flush native diagnostic messages after JNI returns.
     *
     * Native callbacks only append to this in-memory list.
     * File I/O is performed after inference, not during token generation.
     */
    private fun flushNativeDiagnostics(messages: List<String>) {
        for (message in messages) {
            try {
                diag(message)
            } catch (t: Throwable) {
                Log.e(
                    TAG,
                    "DIAG NATIVE_DIAGNOSTIC_FLUSH_FAILED",
                    t
                )
            }
        }
    }

    override suspend fun predictWithImages(
        systemPrompt: String?,
        textPrompt: String,
        images: List<Bitmap>
    ): Result<String> = withContext(Dispatchers.Default) {

        val requestStart = SystemClock.elapsedRealtime()
        diag("DIAG REQUEST_START images=${images.size}")

        try {
            mutex.withLock {
                val lockElapsed =
                    SystemClock.elapsedRealtime() - requestStart

                diag("DIAG MUTEX_ACQUIRED elapsed=${lockElapsed}ms")

                if (closed) {
                    error("Local VLM client has already been closed")
                }

                val loadStart = SystemClock.elapsedRealtime()

                if (!ensureEngine()) {
                    error(
                        "On-device model not ready. " +
                            "Download \"${config.localModelId}\" in Settings."
                    )
                }

                diag(
                    "DIAG ENGINE_READY elapsed=" +
                        "${SystemClock.elapsedRealtime() - loadStart}ms"
                )

                val prompt = if (systemPrompt.isNullOrBlank()) {
                    textPrompt
                } else {
                    "$systemPrompt\n\n$textPrompt"
                }

                diag("DIAG IMAGE_ENCODING_START count=${images.size}")

                val encodeStart = SystemClock.elapsedRealtime()

                val jpegs = images.mapIndexed { index, bitmap ->
                    val imageStart = SystemClock.elapsedRealtime()
                    val jpeg = encodeJpeg(bitmap)

                    diag(
                        "DIAG IMAGE_ENCODED index=$index " +
                            "size=${jpeg.size} bytes " +
                            "elapsed=${SystemClock.elapsedRealtime() - imageStart}ms"
                    )

                    jpeg
                }.toTypedArray()

                diag(
                    "DIAG IMAGE_ENCODING_END elapsed=" +
                        "${SystemClock.elapsedRealtime() - encodeStart}ms"
                )

                diag(
                    "DIAG JNI_PREDICT_START " +
                        "images=${jpegs.size} promptChars=${prompt.length}"
                )

                val predictStart = SystemClock.elapsedRealtime()

                // Buffer native messages in memory.
                // Do not write diagnostic files from the JNI callback.
                val nativeDiagnostics = ArrayList<String>()

                val out = try {
                    engine.predict(
                        prompt,
                        jpegs,
                        MAX_TOKENS
                    ) { message ->
                        synchronized(nativeDiagnostics) {
                            if (
                                nativeDiagnostics.size <
                                MAX_NATIVE_DIAGNOSTIC_MESSAGES
                            ) {
                                nativeDiagnostics.add(message)
                            }
                        }
                    }
                } finally {
                    val messages = synchronized(nativeDiagnostics) {
                        nativeDiagnostics.toList()
                    }

                    flushNativeDiagnostics(messages)
                }

                diag(
                    "DIAG JNI_PREDICT_END elapsed=" +
                        "${SystemClock.elapsedRealtime() - predictStart}ms " +
                        "outputChars=${out.length}"
                )

                if (out.isBlank()) {
                    error("Empty response from on-device model")
                }

                diag(
                    "DIAG REQUEST_SUCCESS totalElapsed=" +
                        "${SystemClock.elapsedRealtime() - requestStart}ms"
                )

                Result.success(out)
            }
        } catch (cancelled: CancellationException) {
            diag(
                "DIAG REQUEST_CANCELLED totalElapsed=" +
                    "${SystemClock.elapsedRealtime() - requestStart}ms"
            )
            throw cancelled
        } catch (t: Throwable) {
            diag(
                "DIAG REQUEST_FAILED totalElapsed=" +
                    "${SystemClock.elapsedRealtime() - requestStart}ms " +
                    "error=${t.message}",
                t
            )
            Result.failure(t)
        }
    }

    /**
     * Synchronous compatibility wrapper.
     *
     * Waits for any active prediction to release the mutex before freeing
     * the native engine.
     */
    fun close() {
        runBlocking {
            mutex.withLock {
                if (closed) {
                    return@withLock
                }

                diag("DIAG ENGINE_CLOSE_START")

                closed = true
                ready = false

                engine.free()

                diag("DIAG ENGINE_CLOSE_COMPLETE")
            }
        }
    }

    private fun encodeJpeg(bitmap: Bitmap): ByteArray {
        val resized = ImageEncoder.resizeForModel(bitmap)

        try {
            return ByteArrayOutputStream().use { out ->
                val success = resized.compress(
                    Bitmap.CompressFormat.JPEG,
                    JPEG_QUALITY,
                    out
                )

                check(success) {
                    "Failed to encode screenshot as JPEG"
                }

                out.toByteArray()
            }
        } finally {
            if (resized !== bitmap && !resized.isRecycled) {
                resized.recycle()
            }
        }
    }

    private fun threadCount(): Int =
        Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

    companion object {
        private const val TAG = "LocalVlmClient"
        private const val N_CTX = 8192
        private const val MAX_TOKENS = 1024
        private const val JPEG_QUALITY = 85
        private const val LOG_FILE_NAME = "local-vlm.log"

        private const val MAX_NATIVE_DIAGNOSTIC_MESSAGES = 512

        private val fileLock = Any()
    }
}
