
package com.mobileagent.app.api

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import com.mobileagent.app.data.ModelDownloadManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File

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

    private fun ensureEngine(): Boolean {
        if (ready) return true

        val start = SystemClock.elapsedRealtime()
        Log.i(TAG, "DIAG ENGINE_LOAD_START")

        val entry = ModelManifest.findById(config.localModelId)
        if (entry == null) {
            Log.e(TAG, "unknown local model id: ${config.localModelId}")
            return false
        }

        val dir = ModelDownloadManager.modelsDir(context)
        val base = File(dir, entry.base.fileName)
        val mmproj = File(dir, entry.mmproj.fileName)

        if (!base.exists() || !mmproj.exists()) {
            Log.e(
                TAG,
                "model files missing for ${entry.id} " +
                    "(base=${base.exists()}, mmproj=${mmproj.exists()})"
            )
            return false
        }

        Log.i(TAG, "DIAG MODEL_FILES_OK")

        ready = engine.load(
            base.absolutePath,
            mmproj.absolutePath,
            threadCount(),
            N_CTX
        )

        val elapsed = SystemClock.elapsedRealtime() - start
        Log.i(TAG, "DIAG ENGINE_LOAD_END success=$ready elapsed=${elapsed}ms")

        if (!ready) {
            Log.e(TAG, "native engine failed to load: ${entry.id}")
        }

        return ready
    }

    override suspend fun predictWithImages(
        systemPrompt: String?,
        textPrompt: String,
        images: List<Bitmap>
    ): Result<String> = withContext(Dispatchers.Default) {

        val requestStart = SystemClock.elapsedRealtime()
        Log.i(TAG, "DIAG REQUEST_START images=${images.size}")

        mutex.withLock {
            runCatching {
                val lockElapsed =
                    SystemClock.elapsedRealtime() - requestStart
                Log.i(TAG, "DIAG MUTEX_ACQUIRED elapsed=${lockElapsed}ms")

                val loadStart = SystemClock.elapsedRealtime()

                if (!ensureEngine()) {
                    error(
                        "On-device model not ready. " +
                            "Download \"${config.localModelId}\" in Settings."
                    )
                }

                Log.i(
                    TAG,
                    "DIAG ENGINE_READY elapsed=" +
                        "${SystemClock.elapsedRealtime() - loadStart}ms"
                )

                val prompt = if (systemPrompt.isNullOrBlank()) {
                    textPrompt
                } else {
                    "$systemPrompt\n\n$textPrompt"
                }

                Log.i(TAG, "DIAG IMAGE_ENCODING_START count=${images.size}")

                val encodeStart = SystemClock.elapsedRealtime()

                val jpegs = images.mapIndexed { index, bitmap ->
                    val imageStart = SystemClock.elapsedRealtime()
                    val jpeg = encodeJpeg(bitmap)

                    Log.i(
                        TAG,
                        "DIAG IMAGE_ENCODED index=$index " +
                            "size=${jpeg.size} bytes " +
                            "elapsed=${SystemClock.elapsedRealtime() - imageStart}ms"
                    )

                    jpeg
                }.toTypedArray()

                Log.i(
                    TAG,
                    "DIAG IMAGE_ENCODING_END elapsed=" +
                        "${SystemClock.elapsedRealtime() - encodeStart}ms"
                )

                Log.i(
                    TAG,
                    "DIAG JNI_PREDICT_START " +
                        "images=${jpegs.size} promptChars=${prompt.length}"
                )

                val predictStart = SystemClock.elapsedRealtime()

                val out = engine.predict(prompt, jpegs, MAX_TOKENS)

                Log.i(
                    TAG,
                    "DIAG JNI_PREDICT_END elapsed=" +
                        "${SystemClock.elapsedRealtime() - predictStart}ms " +
                        "outputChars=${out.length}"
                )

                if (out.isBlank()) {
                    error("Empty response from on-device model")
                }

                Log.i(
                    TAG,
                    "DIAG REQUEST_SUCCESS totalElapsed=" +
                        "${SystemClock.elapsedRealtime() - requestStart}ms"
                )

                out
            }.onFailure {
                Log.e(
                    TAG,
                    "DIAG REQUEST_FAILED totalElapsed=" +
                        "${SystemClock.elapsedRealtime() - requestStart}ms " +
                        "error=${it.message}",
                    it
                )
            }
        }
    }

    /** Frees the cached native engine. Safe to call multiple times. */
    fun close() {
        Log.i(TAG, "DIAG ENGINE_CLOSE")
        engine.free()
        ready = false
    }

    private fun encodeJpeg(bitmap: Bitmap): ByteArray {
        val resized = ImageEncoder.resizeForModel(bitmap)
        val out = ByteArrayOutputStream()

        resized.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)

        if (resized !== bitmap) {
            resized.recycle()
        }

        return out.toByteArray()
    }

    private fun threadCount(): Int =
        Runtime.getRuntime().availableProcessors().coerceIn(2, 6)

    companion object {
        private const val TAG = "LocalVlmClient"
        private const val N_CTX = 8192
        private const val MAX_TOKENS = 1024
        private const val JPEG_QUALITY = 85
    }
}
