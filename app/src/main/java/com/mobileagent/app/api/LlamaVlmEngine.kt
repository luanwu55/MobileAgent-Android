
package com.mobileagent.app.api

import android.os.SystemClock
import android.util.Log

/**
 * Receives diagnostic messages from the native inference engine.
 */
fun interface NativeDiagnosticCallback {
    fun onDiagnostic(message: String)
}

/**
 * Thin Kotlin facade over the native llama.cpp + libmtmd engine.
 *
 * All native handle operations are serialized by nativeLock.
 * A native handle must never be freed while inference is running.
 */
class LlamaVlmEngine {

    private val nativeLock = Any()

    private var handle: Long = 0L

    val isLoaded: Boolean
        get() = synchronized(nativeLock) {
            handle != 0L
        }

    /** Loads the base GGUF + mmproj projector. Returns true on success. */
    fun load(
        modelPath: String,
        mmprojPath: String,
        nThreads: Int,
        nCtx: Int
    ): Boolean {
        return synchronized(nativeLock) {
            if (handle != 0L) {
                return@synchronized true
            }

            val start = SystemClock.elapsedRealtime()

            Log.i(
                TAG,
                "DIAG JNI_INIT_START threads=$nThreads nCtx=$nCtx"
            )

            try {
                ensureLibraryLoaded()

                val newHandle = nativeInit(
                    modelPath,
                    mmprojPath,
                    nThreads,
                    nCtx
                )

                handle = newHandle

                Log.i(
                    TAG,
                    "DIAG JNI_INIT_END success=${handle != 0L} " +
                        "elapsed=${SystemClock.elapsedRealtime() - start}ms"
                )

                handle != 0L
            } catch (t: Throwable) {
                Log.e(
                    TAG,
                    "DIAG JNI_INIT_FAILED elapsed=" +
                        "${SystemClock.elapsedRealtime() - start}ms",
                    t
                )
                throw t
            }
        }
    }

    /** Runs one prediction over a text prompt + encoded images. */
    fun predict(
        prompt: String,
        images: Array<ByteArray>,
        maxTokens: Int,
        onDiagnostic: (String) -> Unit
    ): String {
        val start = SystemClock.elapsedRealtime()

        Log.i(
            TAG,
            "DIAG ENGINE_PREDICT_START " +
                "images=${images.size} maxTokens=$maxTokens " +
                "promptChars=${prompt.length}"
        )

        val result = synchronized(nativeLock) {
            check(handle != 0L) {
                "LlamaVlmEngine not loaded"
            }

            val callback = NativeDiagnosticCallback { message ->
                try {
                    onDiagnostic(message)
                } catch (t: Throwable) {
                    Log.e(
                        TAG,
                        "DIAG NATIVE_CALLBACK_FAILED",
                        t
                    )
                }
            }

            nativePredict(
                handle,
                prompt,
                images,
                maxTokens,
                callback
            )
        }

        Log.i(
            TAG,
            "DIAG ENGINE_PREDICT_END " +
                "elapsed=${SystemClock.elapsedRealtime() - start}ms " +
                "outputChars=${result.length}"
        )

        return result
    }

    /** Result of a text-only latency benchmark. */
    data class BenchResult(
        val ttftMs: Double,
        val interTokenMs: Double,
        val tokens: Int
    ) {
        val tokensPerSec: Double
            get() = if (interTokenMs > 0) {
                1000.0 / interTokenMs
            } else {
                0.0
            }
    }

    fun benchmark(
        prompt: String,
        maxTokens: Int
    ): BenchResult {
        val r = synchronized(nativeLock) {
            check(handle != 0L) {
                "LlamaVlmEngine not loaded"
            }

            nativeBenchmark(
                handle,
                prompt,
                maxTokens
            )
        }

        val ttftMs =
            if (r.isNotEmpty()) r[0] / 1000.0 else 0.0

        val nTok =
            if (r.size >= 3) r[2].toInt() else 0

        val interTokenMs =
            if (nTok > 1) {
                (r[1] / 1000.0) / (nTok - 1)
            } else {
                0.0
            }

        return BenchResult(
            ttftMs,
            interTokenMs,
            nTok
        )
    }

    /** Frees the native handle. Safe to call multiple times. */
    fun free() {
        synchronized(nativeLock) {
            val oldHandle = handle

            if (oldHandle == 0L) {
                return@synchronized
            }

            Log.i(TAG, "DIAG JNI_FREE_START")

            // Prevent a second free if nativeFree returns exceptionally.
            handle = 0L

            nativeFree(oldHandle)

            Log.i(TAG, "DIAG JNI_FREE_END")
        }
    }

    private external fun nativeInit(
        modelPath: String,
        mmprojPath: String,
        nThreads: Int,
        nCtx: Int
    ): Long

    private external fun nativePredict(
        handle: Long,
        prompt: String,
        images: Array<ByteArray>,
        maxTokens: Int,
        diagnosticCallback: NativeDiagnosticCallback
    ): String

    private external fun nativeBenchmark(
        handle: Long,
        prompt: String,
        maxTokens: Int
    ): LongArray

    private external fun nativeFree(handle: Long)

    companion object {
        private const val TAG = "LlamaVlmEngine"

        @Volatile
        private var libraryLoaded = false

        private fun ensureLibraryLoaded() {
            if (libraryLoaded) return

            synchronized(this) {
                if (!libraryLoaded) {
                    Log.i(
                        TAG,
                        "DIAG NATIVE_LIBRARY_LOAD_START"
                    )

                    System.loadLibrary("vlmjni")

                    libraryLoaded = true

                    Log.i(
                        TAG,
                        "DIAG NATIVE_LIBRARY_LOAD_END"
                    )
                }
            }
        }
    }
}
