
// JNI bridge: on-device vision-language inference via llama.cpp + libmtmd.
// This file targets the llama.cpp submodule API pinned by this repository.

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "chat.h"

#define LOG_TAG "vlmjni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

using NativeClock = std::chrono::steady_clock;

static long long elapsedMs(NativeClock::time_point start) {
    return static_cast<long long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                    NativeClock::now() - start).count());
}

static long long elapsedUs(NativeClock::time_point start) {
    return static_cast<long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                    NativeClock::now() - start).count());
}

// JNI strings are UTF-16. Do not use GetStringUTFChars/NewStringUTF for
// arbitrary model text: those APIs use Modified UTF-8, not standard UTF-8.
static std::string jstringToUtf8(JNIEnv * env, jstring value) {
    if (!env || !value) {
        throw std::invalid_argument("null Java string");
    }

    const jsize length = env->GetStringLength(value);
    if (env->ExceptionCheck()) {
        throw std::runtime_error("GetStringLength failed");
    }

    const jchar * chars = env->GetStringChars(value, nullptr);
    if (!chars) {
        throw std::runtime_error("GetStringChars failed");
    }

    struct ReleaseChars {
        JNIEnv * env;
        jstring value;
        const jchar * chars;
        ~ReleaseChars() {
            if (chars) env->ReleaseStringChars(value, chars);
        }
    } release{env, value, chars};

    std::string out;
    out.reserve(static_cast<size_t>(length) * 3U);

    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800U && cp <= 0xDBFFU) {
            if (i + 1 < length) {
                const uint32_t low = chars[i + 1];
                if (low >= 0xDC00U && low <= 0xDFFFU) {
                    cp = 0x10000U + ((cp - 0xD800U) << 10U) + (low - 0xDC00U);
                    ++i;
                } else {
                    cp = 0xFFFDU;
                }
            } else {
                cp = 0xFFFDU;
            }
        } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
            cp = 0xFFFDU;
        }

        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }

    return out;
}

static void appendUtf16(std::vector<jchar> & out, uint32_t cp) {
    if (cp <= 0xFFFFU) {
        out.push_back(static_cast<jchar>(cp));
    } else {
        cp -= 0x10000U;
        out.push_back(static_cast<jchar>(0xD800U + (cp >> 10U)));
        out.push_back(static_cast<jchar>(0xDC00U + (cp & 0x3FFU)));
    }
}

// Decode standard UTF-8. Invalid sequences are replaced with U+FFFD so a
// malformed model token can never crash JNI string creation.
static std::vector<jchar> utf8ToUtf16(const std::string & input) {
    std::vector<jchar> out;
    out.reserve(input.size());

    size_t i = 0;
    while (i < input.size()) {
        const uint8_t c0 = static_cast<uint8_t>(input[i]);
        uint32_t cp = 0xFFFDU;
        size_t count = 1;

        if (c0 <= 0x7FU) {
            cp = c0;
        } else if (c0 >= 0xC2U && c0 <= 0xDFU && i + 1 < input.size()) {
            const uint8_t c1 = static_cast<uint8_t>(input[i + 1]);
            if ((c1 & 0xC0U) == 0x80U) {
                cp = ((c0 & 0x1FU) << 6U) | (c1 & 0x3FU);
                count = 2;
            }
        } else if (c0 >= 0xE0U && c0 <= 0xEFU && i + 2 < input.size()) {
            const uint8_t c1 = static_cast<uint8_t>(input[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(input[i + 2]);
            if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
                !(c0 == 0xE0U && c1 < 0xA0U) &&
                !(c0 == 0xEDU && c1 >= 0xA0U)) {
                cp = ((c0 & 0x0FU) << 12U) |
                     ((c1 & 0x3FU) << 6U) | (c2 & 0x3FU);
                count = 3;
            }
        } else if (c0 >= 0xF0U && c0 <= 0xF4U && i + 3 < input.size()) {
            const uint8_t c1 = static_cast<uint8_t>(input[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(input[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(input[i + 3]);
            if ((c1 & 0xC0U) == 0x80U && (c2 & 0xC0U) == 0x80U &&
                (c3 & 0xC0U) == 0x80U &&
                !(c0 == 0xF0U && c1 < 0x90U) &&
                !(c0 == 0xF4U && c1 > 0x8FU)) {
                cp = ((c0 & 0x07U) << 18U) |
                     ((c1 & 0x3FU) << 12U) |
                     ((c2 & 0x3FU) << 6U) | (c3 & 0x3FU);
                count = 4;
            }
        }

        appendUtf16(out, cp);
        i += count;
    }

    return out;
}

static jstring newJavaString(JNIEnv * env, const std::string & utf8) {
    if (!env || env->ExceptionCheck()) return nullptr;
    const std::vector<jchar> chars = utf8ToUtf16(utf8);
    if (chars.size() > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
        throw std::length_error("UTF-16 result exceeds JNI string limit");
    }
    const jchar empty = 0;
    return env->NewString(chars.empty() ? &empty : chars.data(),
                          static_cast<jsize>(chars.size()));
}

static jstring newEmptyString(JNIEnv * env) {
    return newJavaString(env, std::string());
}

struct NativeDiag {
    JNIEnv * env = nullptr;
    jobject callback = nullptr;
    jclass callbackClass = nullptr;
    jmethodID method = nullptr;
    bool enabled = false;

    NativeDiag(JNIEnv * e, jobject cb) : env(e), callback(cb) {
        if (!env || !callback) return;
        callbackClass = env->GetObjectClass(callback);
        if (!callbackClass || env->ExceptionCheck()) {
            clearCallbackException();
            return;
        }
        method = env->GetMethodID(callbackClass, "onDiagnostic", "(Ljava/lang/String;)V");
        if (!method || env->ExceptionCheck()) {
            clearCallbackException();
            return;
        }
        enabled = true;
    }

    void clearCallbackException() {
        if (env && env->ExceptionCheck()) env->ExceptionClear();
    }

    void emit(const char * message) {
        LOGI("%s", message ? message : "");
        if (!enabled || !message || env->ExceptionCheck()) return;
        try {
            jstring value = newJavaString(env, message);
            if (!value || env->ExceptionCheck()) {
                clearCallbackException();
                enabled = false;
                return;
            }
            env->CallVoidMethod(callback, method, value);
            env->DeleteLocalRef(value);
            if (env->ExceptionCheck()) {
                clearCallbackException();
                enabled = false;
            }
        } catch (...) {
            clearCallbackException();
            enabled = false;
        }
    }

    void emitf(const char * format, ...) {
        char buffer[768];
        va_list args;
        va_start(args, format);
        vsnprintf(buffer, sizeof(buffer), format, args);
        va_end(args);
        emit(buffer);
    }

    void errorf(const char * format, ...) {
        char buffer[768];
        va_list args;
        va_start(args, format);
        vsnprintf(buffer, sizeof(buffer), format, args);
        va_end(args);
        LOGE("%s", buffer);
        if (enabled) emit(buffer);
    }

    ~NativeDiag() {
        if (env && callbackClass) env->DeleteLocalRef(callbackClass);
    }
};

struct BitmapDeleter {
    void operator()(mtmd_bitmap * value) const {
        if (value) mtmd_bitmap_free(value);
    }
};
using BitmapPtr = std::unique_ptr<mtmd_bitmap, BitmapDeleter>;

struct ChunksDeleter {
    void operator()(mtmd_input_chunks * value) const {
        if (value) mtmd_input_chunks_free(value);
    }
};
using ChunksPtr = std::unique_ptr<mtmd_input_chunks, ChunksDeleter>;

struct SamplerDeleter {
    void operator()(llama_sampler * value) const {
        if (value) llama_sampler_free(value);
    }
};
using SamplerPtr = std::unique_ptr<llama_sampler, SamplerDeleter>;

struct BatchGuard {
    llama_batch value{};
    bool initialized = false;

    explicit BatchGuard(int32_t capacity) {
        value = llama_batch_init(capacity, 0, 1);
        initialized = true;
        if (!value.token || !value.pos || !value.n_seq_id ||
            !value.seq_id || !value.logits) {
            llama_batch_free(value);
            initialized = false;
            throw std::runtime_error("llama_batch_init returned incomplete buffers");
        }
    }

    ~BatchGuard() {
        if (initialized) llama_batch_free(value);
    }

    BatchGuard(const BatchGuard &) = delete;
    BatchGuard & operator=(const BatchGuard &) = delete;
};

struct VlmContext {
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;

    common_chat_templates_ptr chatTemplates;

    int n_threads = 4;
    int32_t n_ctx = 8192;
    int32_t n_batch = 512;

    ~VlmContext() {
        // Release chat templates before their associated model.
        chatTemplates.reset();

        if (mctx) {
            mtmd_free(mctx);
            mctx = nullptr;
        }

        if (lctx) {
            llama_free(lctx);
            lctx = nullptr;
        }

        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
    }

    VlmContext() = default;
    VlmContext(const VlmContext &) = delete;
    VlmContext & operator=(const VlmContext &) = delete;
};

static std::once_flag backendInitFlag;

static void addSamplerOrThrow(llama_sampler * chain, llama_sampler * child,
                              const char * name) {
    if (!chain) {
        if (child) llama_sampler_free(child);
        throw std::runtime_error("sampler chain is null");
    }
    if (!child) {
        throw std::runtime_error(std::string("sampler init failed: ") + name);
    }
    // llama_sampler_chain_add takes ownership of child.
    llama_sampler_chain_add(chain, child);
}

static SamplerPtr makePredictSampler() {
    SamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!chain) throw std::runtime_error("sampler chain initialization failed");
    addSamplerOrThrow(chain.get(), llama_sampler_init_penalties(64, 1.05f, 0.0f, 0.0f), "penalties");
    addSamplerOrThrow(chain.get(), llama_sampler_init_top_k(100), "top_k");
    addSamplerOrThrow(chain.get(), llama_sampler_init_top_p(0.8f, 1), "top_p");
    addSamplerOrThrow(chain.get(), llama_sampler_init_temp(0.7f), "temperature");
    addSamplerOrThrow(chain.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED), "distribution");
    return chain;
}

static SamplerPtr makeBenchmarkSampler() {
    SamplerPtr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!chain) throw std::runtime_error("benchmark sampler chain initialization failed");
    addSamplerOrThrow(chain.get(), llama_sampler_init_temp(0.7f), "benchmark temperature");
    addSamplerOrThrow(chain.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED), "benchmark distribution");
    return chain;
}

static void setSingleTokenBatch(BatchGuard & batch, llama_token token, llama_pos pos) {
    batch.value.n_tokens = 1;
    batch.value.token[0] = token;
    batch.value.pos[0] = pos;
    batch.value.n_seq_id[0] = 1;
    if (!batch.value.seq_id[0]) {
        throw std::runtime_error("llama batch sequence-id buffer is null");
    }
    batch.value.seq_id[0][0] = 0;
    batch.value.logits[0] = 1;
}

// llama_token_to_piece returns a negative required byte count when the supplied
// output buffer is too small. Retry using that exact required size.
static std::string tokenToPiece(const llama_vocab * vocab, llama_token token) {
    constexpr size_t INITIAL_CAPACITY = 256;
    constexpr size_t MAX_PIECE_CAPACITY = 1024U * 1024U;
    std::vector<char> buffer(INITIAL_CAPACITY);

    int32_t count = llama_token_to_piece(
            vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);

    if (count < 0) {
        const int64_t required = -static_cast<int64_t>(count);
        if (required <= 0 || static_cast<uint64_t>(required) > MAX_PIECE_CAPACITY) {
            throw std::runtime_error("token piece required size is invalid");
        }
        buffer.resize(static_cast<size_t>(required));
        count = llama_token_to_piece(
                vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    }

    if (count < 0 || static_cast<size_t>(count) > buffer.size()) {
        throw std::runtime_error("llama_token_to_piece failed after buffer resize");
    }
    return count > 0 ? std::string(buffer.data(), static_cast<size_t>(count)) : std::string();
}

static size_t countMarkers(const std::string & prompt, const std::string & marker) {
    if (marker.empty()) throw std::runtime_error("libmtmd returned an empty media marker");
    size_t count = 0;
    size_t pos = 0;
    while ((pos = prompt.find(marker, pos)) != std::string::npos) {
        ++count;
        pos += marker.size();
    }
    return count;
}

static void checkContextCapacity(const VlmContext * vlm, llama_pos position,
                                 llama_pos additional, const char * stage) {
    if (!vlm || position < 0 || additional < 0 ||
        position > static_cast<llama_pos>(vlm->n_ctx) ||
        additional > static_cast<llama_pos>(vlm->n_ctx) - position) {
        throw std::runtime_error(std::string("context capacity exceeded at ") + stage);
    }
}

static jlongArray makeBenchmarkResult(JNIEnv * env, jlong ttft, jlong decode, jlong tokens) {
    jlong values[3] = {ttft, decode, tokens};
    jlongArray result = env->NewLongArray(3);
    if (!result || env->ExceptionCheck()) return nullptr;
    env->SetLongArrayRegion(result, 0, 3, values);
    if (env->ExceptionCheck()) return nullptr;
    return result;
}

static std::string formatUserPrompt(
        const VlmContext * vlm,
        const std::string & prompt) {
    if (!vlm || !vlm->chatTemplates) {
        throw std::runtime_error("chat templates are not initialized");
    }

    common_chat_msg message;
    message.role = "user";
    message.content = prompt;

    const std::string formatted = common_chat_format_single(
            vlm->chatTemplates.get(),
            {},
            message,
            true,
            true);

    if (formatted.empty()) {
        throw std::runtime_error("chat template produced an empty prompt");
    }

    return formatted;
}

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeInit(
        JNIEnv * env, jobject /*thiz*/,
        jstring jModelPath, jstring jMmprojPath,
        jstring jNativeLibraryDir, jint nThreads, jint nCtx) {
    LOGI("DIAG JNI_INIT_NATIVE_START");

    try {
        if (!env || !jModelPath || !jMmprojPath ||
            !jNativeLibraryDir) {
            throw std::invalid_argument(
                    "model path, mmproj path or native library directory is null");
        }

        const std::string modelPath = jstringToUtf8(env, jModelPath);
        const std::string mmprojPath = jstringToUtf8(env, jMmprojPath);
        const std::string nativeLibraryDir =
                jstringToUtf8(env, jNativeLibraryDir);

        if (modelPath.empty() || mmprojPath.empty() ||
            nativeLibraryDir.empty()) {
            throw std::invalid_argument(
                    "model path, mmproj path or native library directory is empty");
        }

        if (nCtx <= 0) {
            throw std::invalid_argument("nCtx must be positive");
        }

        const int threads = std::max(1, static_cast<int>(nThreads));

        LOGI("DIAG BACKEND_LOAD_START dir=%s",
             nativeLibraryDir.c_str());

        std::call_once(backendInitFlag, [&]() {
            ggml_backend_load_all_from_path(
                    nativeLibraryDir.c_str());

            ggml_backend_reg_t cpuReg =
                    ggml_backend_reg_by_name("CPU");

            if (!cpuReg) {
                throw std::runtime_error(
                        "CPU dynamic backend registration failed");
            }

            LOGI("DIAG BACKEND_CPU_REGISTERED devices=%zu",
                 ggml_backend_reg_dev_count(cpuReg));

            ggml_backend_reg_t openclReg =
                    ggml_backend_reg_by_name("OPENCL");

            if (openclReg) {
                LOGI("DIAG BACKEND_OPENCL_REGISTERED devices=%zu",
                     ggml_backend_reg_dev_count(openclReg));
            } else {
                LOGI("DIAG BACKEND_OPENCL_NOT_REGISTERED");
            }

            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);

                LOGI("DIAG BACKEND_REG name=%s devices=%zu",
                     ggml_backend_reg_name(reg),
                     ggml_backend_reg_dev_count(reg));
            }
        });

        llama_backend_init();

        LOGI("DIAG BACKEND_LOAD_COMPLETE");

        std::unique_ptr<VlmContext> vlm(new VlmContext());
        vlm->n_threads = threads;
        vlm->n_ctx = nCtx;
        vlm->n_batch = std::max(1, std::min<int32_t>(512, nCtx));

        llama_model_params modelParams = llama_model_default_params();
        modelParams.n_gpu_layers = 0;
        vlm->model = llama_model_load_from_file(modelPath.c_str(), modelParams);
        if (!vlm->model) throw std::runtime_error("failed to load base model");

        // Initialize the model's native chat template from GGUF metadata.
        const char * modelTemplate =
                llama_model_chat_template(vlm->model, nullptr);

        if (!modelTemplate || modelTemplate[0] == '\0') {
            throw std::runtime_error(
                    "model GGUF does not contain a default chat template");
        }

        vlm->chatTemplates =
                common_chat_templates_init(vlm->model, "");

        if (!vlm->chatTemplates) {
            throw std::runtime_error(
                    "failed to initialize model chat templates");
        }

        if (!common_chat_templates_was_explicit(vlm->chatTemplates.get())) {
            throw std::runtime_error(
                    "model chat template is not explicitly defined");
        }

        LOGI("DIAG CHAT_TEMPLATE_INITIALIZED");
        llama_context_params contextParams = llama_context_default_params();
        contextParams.n_ctx = static_cast<uint32_t>(nCtx);
        contextParams.n_batch = static_cast<uint32_t>(vlm->n_batch);
        contextParams.n_threads = threads;
        contextParams.n_threads_batch = threads;
        vlm->lctx = llama_init_from_model(vlm->model, contextParams);
        if (!vlm->lctx) throw std::runtime_error("failed to create llama context");

        mtmd_context_params mtmdParams = mtmd_context_params_default();
        mtmdParams.use_gpu = false;
        mtmdParams.n_threads = threads;
        mtmdParams.print_timings = false;
        vlm->mctx = mtmd_init_from_file(mmprojPath.c_str(), vlm->model, mtmdParams);
        if (!vlm->mctx) throw std::runtime_error("failed to initialize mtmd projector");
        if (!mtmd_support_vision(vlm->mctx)) {
            throw std::runtime_error("loaded mmproj does not support vision input");
        }

        LOGI("DIAG JNI_INIT_NATIVE_END n_ctx=%d threads=%d n_batch=%d",
             nCtx, threads, vlm->n_batch);
        return reinterpret_cast<jlong>(vlm.release());
        } catch (const std::exception & e) {
        LOGE("DIAG JNI_INIT_FAILED: %s", e.what());

        if (env && !env->ExceptionCheck()) {
            jclass exceptionClass =
                    env->FindClass("java/lang/IllegalStateException");

            if (exceptionClass) {
                env->ThrowNew(exceptionClass, e.what());
                env->DeleteLocalRef(exceptionClass);
            }
        }

    } catch (...) {
        LOGE("DIAG JNI_INIT_FAILED: unknown native exception");

        if (env && !env->ExceptionCheck()) {
            jclass exceptionClass =
                    env->FindClass("java/lang/IllegalStateException");

            if (exceptionClass) {
                env->ThrowNew(
                        exceptionClass,
                        "Unknown native model initialization error");
                env->DeleteLocalRef(exceptionClass);
            }
        }
    }

    return 0;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativePredict(
        JNIEnv * env, jobject /*thiz*/,
        jlong handle, jstring jPrompt, jobjectArray jImages,
        jint maxTokens, jobject diagnosticCallback) {
    const auto tStart = NativeClock::now();
    NativeDiag diag(env, diagnosticCallback);
    auto * vlm = reinterpret_cast<VlmContext *>(handle);

    if (!env || !vlm || !vlm->model || !vlm->lctx || !vlm->mctx) {
        diag.errorf("DIAG CPP_INVALID_HANDLE");
        return env ? newEmptyString(env) : nullptr;
    }

    try {
        if (!jPrompt) throw std::invalid_argument("prompt is null");
        const int imageCount = jImages ? env->GetArrayLength(jImages) : 0;
        if (env->ExceptionCheck()) return nullptr;
        diag.emitf("DIAG CPP_PREDICT_START images=%d maxTokens=%d", imageCount, maxTokens);

        auto stage = NativeClock::now();
        diag.emit("DIAG CPP_KV_CLEAR_START");
        llama_memory_clear(llama_get_memory(vlm->lctx), true);
        diag.emitf("DIAG CPP_KV_CLEAR_END elapsed_ms=%lld", elapsedMs(stage));

        std::string prompt = jstringToUtf8(env, jPrompt);
        diag.emitf("DIAG CPP_PROMPT_READY chars=%zu", prompt.size());

        std::vector<BitmapPtr> bitmapOwners;
        bitmapOwners.reserve(static_cast<size_t>(imageCount));
        stage = NativeClock::now();
        diag.emitf("DIAG CPP_IMAGE_DECODE_START count=%d", imageCount);

        for (int i = 0; i < imageCount; ++i) {
            jobject item = env->GetObjectArrayElement(jImages, i);
            if (env->ExceptionCheck()) return nullptr;
            if (!item) {
                throw std::runtime_error("image byte array is null at index " + std::to_string(i));
            }
            jbyteArray array = static_cast<jbyteArray>(item);
            const jsize length = env->GetArrayLength(array);
            if (env->ExceptionCheck()) {
                env->DeleteLocalRef(array);
                return nullptr;
            }
            if (length <= 0) {
                env->DeleteLocalRef(array);
                throw std::runtime_error("image byte array is empty at index " + std::to_string(i));
            }

            jbyte * bytes = env->GetByteArrayElements(array, nullptr);
            if (!bytes || env->ExceptionCheck()) {
                if (bytes) env->ReleaseByteArrayElements(array, bytes, JNI_ABORT);
                env->DeleteLocalRef(array);
                throw std::runtime_error("GetByteArrayElements failed at image index " + std::to_string(i));
            }

            const auto imageStart = NativeClock::now();
            mtmd_bitmap * bitmap = mtmd_helper_bitmap_init_from_buf(
                    vlm->mctx, reinterpret_cast<const unsigned char *>(bytes),
                    static_cast<size_t>(length));
            env->ReleaseByteArrayElements(array, bytes, JNI_ABORT);
            env->DeleteLocalRef(array);
            if (env->ExceptionCheck()) return nullptr;
            if (!bitmap) {
                throw std::runtime_error("image decode failed at index " + std::to_string(i));
            }
            bitmapOwners.emplace_back(BitmapPtr(bitmap));
            diag.emitf("DIAG CPP_IMAGE_DECODE_ONE_END index=%d success=1 elapsed_ms=%lld",
                       i, elapsedMs(imageStart));
        }
        diag.emitf("DIAG CPP_IMAGE_DECODE_END decoded=%zu total=%d elapsed_ms=%lld",
                   bitmapOwners.size(), imageCount, elapsedMs(stage));

        const std::string marker = mtmd_default_marker();
        const size_t markerCount = countMarkers(prompt, marker);
        diag.emitf("DIAG CPP_MEDIA_MARKERS prompt=%zu images=%zu",
                   markerCount, bitmapOwners.size());
        if (markerCount > bitmapOwners.size()) {
            throw std::runtime_error("prompt contains more media markers than decoded images");
        }
        if (markerCount < bitmapOwners.size()) {
            std::string prefix;
            for (size_t i = markerCount; i < bitmapOwners.size(); ++i) {
                prefix += marker;
                prefix += '\n';
            }
            prompt = prefix + prompt;
        }

        std::vector<const mtmd_bitmap *> bitmapRefs;
        bitmapRefs.reserve(bitmapOwners.size());
        for (const auto & bitmap : bitmapOwners) bitmapRefs.push_back(bitmap.get());

        const std::string formattedPrompt =
                formatUserPrompt(vlm, prompt);

        mtmd_input_text inputText{};
        inputText.text = formattedPrompt.c_str();
        inputText.add_special = true;
        inputText.parse_special = true;

        ChunksPtr chunks(mtmd_input_chunks_init());
        if (!chunks) throw std::runtime_error("mtmd_input_chunks_init failed");

        stage = NativeClock::now();
        diag.emitf("DIAG CPP_TOKENIZE_START images=%zu prompt_chars=%zu",
                   bitmapRefs.size(), prompt.size());
        const int32_t tokenizeRc = mtmd_tokenize(
                vlm->mctx, chunks.get(), &inputText,
                bitmapRefs.empty() ? nullptr : bitmapRefs.data(), bitmapRefs.size());
        diag.emitf("DIAG CPP_TOKENIZE_END rc=%d elapsed_ms=%lld",
                   tokenizeRc, elapsedMs(stage));
        if (tokenizeRc != 0) {
            throw std::runtime_error("mtmd_tokenize failed rc=" + std::to_string(tokenizeRc));
        }

        llama_pos nPast = 0;
        const size_t chunkCount = mtmd_input_chunks_size(chunks.get());
        if (chunkCount == 0) throw std::runtime_error("tokenization produced no input chunks");
        diag.emitf("DIAG CPP_PREFILL_START chunks=%zu", chunkCount);
        stage = NativeClock::now();

        for (size_t i = 0; i < chunkCount; ++i) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks.get(), i);
            if (!chunk) throw std::runtime_error("mtmd returned a null input chunk");

            const mtmd_input_chunk_type type = mtmd_input_chunk_get_type(chunk);
            const size_t tokenCount = mtmd_input_chunk_get_n_tokens(chunk);
            const llama_pos positionCount = mtmd_input_chunk_get_n_pos(chunk);
            const char * typeName = type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" :
                                    type == MTMD_INPUT_CHUNK_TYPE_IMAGE ? "image" :
                                    type == MTMD_INPUT_CHUNK_TYPE_AUDIO ? "audio" : "unknown";
            diag.emitf("DIAG PREFILL_CHUNK_START index=%zu type=%s tokens=%zu positions=%lld n_past=%lld",
                       i, typeName, tokenCount, static_cast<long long>(positionCount),
                       static_cast<long long>(nPast));
            checkContextCapacity(vlm, nPast, positionCount, "prefill");

            llama_pos nextPast = nPast;
            const bool logitsLast = (i + 1 == chunkCount);
            int32_t rc = 0;
            const auto chunkStart = NativeClock::now();

            if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                rc = mtmd_helper_eval_chunk_single(
                        vlm->mctx, vlm->lctx, chunk, nPast, 0,
                        vlm->n_batch, logitsLast, &nextPast);
            } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                rc = mtmd_encode_chunk(vlm->mctx, chunk);
                if (rc == 0) {
                    float * embeddings = mtmd_get_output_embd(vlm->mctx);
                    if (!embeddings) {
                        throw std::runtime_error("mtmd_get_output_embd returned null");
                    }
                    rc = mtmd_helper_decode_image_chunk(
                            vlm->mctx, vlm->lctx, chunk, embeddings,
                            nPast, 0, vlm->n_batch, &nextPast);
                }
            } else {
                throw std::runtime_error(std::string("unsupported multimodal chunk type: ") + typeName);
            }

            diag.emitf("DIAG PREFILL_CHUNK_END index=%zu type=%s rc=%d elapsed_ms=%lld next_past=%lld",
                       i, typeName, rc, elapsedMs(chunkStart), static_cast<long long>(nextPast));
            if (rc != 0) {
                throw std::runtime_error("prefill chunk failed rc=" + std::to_string(rc));
            }
            if (nextPast <= nPast) {
                throw std::runtime_error("prefill did not advance the context position");
            }
            checkContextCapacity(vlm, 0, nextPast, "prefill result");
            nPast = nextPast;
        }

        diag.emitf("DIAG CPP_PREFILL_END n_past=%lld elapsed_ms=%lld",
                   static_cast<long long>(nPast), elapsedMs(stage));
        chunks.reset();
        bitmapOwners.clear();

        const llama_vocab * vocab = llama_model_get_vocab(vlm->model);
        if (!vocab) throw std::runtime_error("llama_model_get_vocab returned null");
        SamplerPtr sampler = makePredictSampler();
        BatchGuard batch(1);

        const int32_t requestedTokens = std::max<int32_t>(0, maxTokens);
        const llama_pos remaining = static_cast<llama_pos>(vlm->n_ctx) - nPast;
        const int32_t tokenLimit = static_cast<int32_t>(
                std::min<llama_pos>(requestedTokens, std::max<llama_pos>(0, remaining)));
        if (tokenLimit <= 0) throw std::runtime_error("no context capacity remains for generation");

        std::string result;
        int32_t generated = 0;
        int32_t sampled = 0;
        long long sampleTotalMs = 0;
        long long decodeTotalMs = 0;
        std::string endReason = "max_tokens";
        stage = NativeClock::now();
        diag.emitf("DIAG CPP_GENERATION_START maxTokens=%d contextRemaining=%lld",
                   tokenLimit, static_cast<long long>(remaining));

        while (generated < tokenLimit) {
            const auto sampleStart = NativeClock::now();
            const llama_token token = llama_sampler_sample(sampler.get(), vlm->lctx, -1);
            sampleTotalMs += elapsedMs(sampleStart);
            ++sampled;

            if (llama_vocab_is_eog(vocab, token)) {
                endReason = "eog";
                diag.emitf("DIAG CPP_GENERATION_EOG generated=%d sampled=%d", generated, sampled);
                break;
            }

            result += tokenToPiece(vocab, token);
            setSingleTokenBatch(batch, token, nPast);

            const auto decodeStart = NativeClock::now();
            const int32_t decodeRc = llama_decode(vlm->lctx, batch.value);
            const long long decodeMs = elapsedMs(decodeStart);
            decodeTotalMs += decodeMs;
            if (decodeRc != 0) {
                endReason = "decode_error";
                diag.errorf("DIAG CPP_DECODE_FAILED generated=%d sampled=%d rc=%d elapsed_ms=%lld",
                            generated, sampled, decodeRc, decodeMs);
                throw std::runtime_error(
                        "llama_decode failed during prediction, rc=" +
                        std::to_string(decodeRc));
            }

            ++nPast;
            ++generated;
            if (generated % 64 == 0) {
                diag.emitf("DIAG CPP_GENERATION_PROGRESS generated=%d sampled=%d result_bytes=%zu sample_total_ms=%lld decode_total_ms=%lld elapsed_ms=%lld",
                           generated, sampled, result.size(), sampleTotalMs,
                           decodeTotalMs, elapsedMs(stage));
            }
        }

        diag.emitf("DIAG CPP_GENERATION_END generated=%d sampled=%d result_bytes=%zu elapsed_ms=%lld end_reason=%s sample_total_ms=%lld decode_total_ms=%lld",
                   generated, sampled, result.size(), elapsedMs(stage), endReason.c_str(),
                   sampleTotalMs, decodeTotalMs);
        diag.emitf("DIAG CPP_PREDICT_END total_elapsed_ms=%lld", elapsedMs(tStart));
        return newJavaString(env, result);

    } catch (const std::exception & e) {
        diag.errorf("DIAG CPP_PREDICT_FAILED total_elapsed_ms=%lld error=%s",
                    elapsedMs(tStart), e.what());
    } catch (...) {
        diag.errorf("DIAG CPP_PREDICT_FAILED total_elapsed_ms=%lld error=unknown_native_exception",
                    elapsedMs(tStart));
    }
    return env->ExceptionCheck() ? nullptr : newEmptyString(env);
}

// Text-only latency benchmark. Returns { ttftMicros, decodeMicros, nTokens }.
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeBenchmark(
        JNIEnv * env, jobject /*thiz*/, jlong handle, jstring jPrompt, jint maxTokens) {
    auto * vlm = reinterpret_cast<VlmContext *>(handle);
    if (!env) return nullptr;
    if (!vlm || !vlm->model || !vlm->lctx || !vlm->mctx || !jPrompt) {
        return makeBenchmarkResult(env, 0, 0, 0);
    }

    const auto totalStart = NativeClock::now();
    try {
        llama_memory_clear(llama_get_memory(vlm->lctx), true);
        const std::string prompt = jstringToUtf8(env, jPrompt);
        const std::string formattedPrompt =
                formatUserPrompt(vlm, prompt);

        mtmd_input_text inputText{};
        inputText.text = formattedPrompt.c_str();
        inputText.add_special = true;
        inputText.parse_special = true;
        ChunksPtr chunks(mtmd_input_chunks_init());
        if (!chunks) throw std::runtime_error("benchmark chunks initialization failed");

        const int32_t tokenizeRc = mtmd_tokenize(vlm->mctx, chunks.get(), &inputText, nullptr, 0);
        if (tokenizeRc != 0) throw std::runtime_error("benchmark tokenize failed");

        llama_pos nPast = 0;
        const int32_t evalRc = mtmd_helper_eval_chunks(
                vlm->mctx, vlm->lctx, chunks.get(), 0, 0,
                vlm->n_batch, true, &nPast);
        chunks.reset();
        if (evalRc != 0) throw std::runtime_error("benchmark prompt evaluation failed");
        checkContextCapacity(vlm, 0, nPast, "benchmark prefill");

        const llama_vocab * vocab = llama_model_get_vocab(vlm->model);
        if (!vocab) throw std::runtime_error("benchmark vocab is null");
        SamplerPtr sampler = makeBenchmarkSampler();
        BatchGuard batch(1);

        const int32_t requested = std::max<int32_t>(0, maxTokens);
        const llama_pos remaining = static_cast<llama_pos>(vlm->n_ctx) - nPast;
        const int32_t tokenLimit = static_cast<int32_t>(
                std::min<llama_pos>(requested, std::max<llama_pos>(0, remaining)));

        jlong ttftUs = 0;
        jlong decodeUs = 0;
        jlong generated = 0;
        bool firstToken = true;
        NativeClock::time_point previousSample = totalStart;

        while (generated < tokenLimit) {
            const llama_token token = llama_sampler_sample(sampler.get(), vlm->lctx, -1);
            const auto sampleComplete = NativeClock::now();
            if (llama_vocab_is_eog(vocab, token)) break;

            if (firstToken) {
                ttftUs = elapsedUs(totalStart);
                firstToken = false;
            } else {
                // Includes the preceding llama_decode plus this sampling step,
                // matching the benchmark's inter-token latency meaning.
                decodeUs += static_cast<jlong>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                                sampleComplete - previousSample).count());
            }
            previousSample = sampleComplete;

            setSingleTokenBatch(batch, token, nPast);
            const int32_t decodeRc = llama_decode(vlm->lctx, batch.value);
            if (decodeRc != 0) {
                LOGE("DIAG JNI_BENCHMARK_DECODE_FAILED generated=%lld rc=%d",
                     static_cast<long long>(generated), decodeRc);
                throw std::runtime_error(
                        "benchmark llama_decode failed, rc=" +
                        std::to_string(decodeRc));
            }
            ++nPast;
            ++generated;
        }

        LOGI("DIAG JNI_BENCHMARK_END tokens=%lld ttft_us=%lld decode_us=%lld elapsed_ms=%lld",
             static_cast<long long>(generated), static_cast<long long>(ttftUs),
             static_cast<long long>(decodeUs), elapsedMs(totalStart));
        return makeBenchmarkResult(env, ttftUs, decodeUs, generated);
    } catch (const std::exception & e) {
        LOGE("DIAG JNI_BENCHMARK_FAILED elapsed_ms=%lld error=%s", elapsedMs(totalStart), e.what());
    } catch (...) {
        LOGE("DIAG JNI_BENCHMARK_FAILED elapsed_ms=%lld error=unknown_native_exception", elapsedMs(totalStart));
    }
    return env->ExceptionCheck() ? nullptr : makeBenchmarkResult(env, 0, 0, 0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeFree(
        JNIEnv * /*env*/, jobject /*thiz*/, jlong handle) {
    auto * vlm = reinterpret_cast<VlmContext *>(handle);
    if (!vlm) return;
    try {
        LOGI("DIAG JNI_FREE_NATIVE_START");
        delete vlm; // VlmContext destructor frees mtmd, context, then model.
        LOGI("DIAG JNI_FREE_NATIVE_END");
    } catch (...) {
        LOGE("DIAG JNI_FREE_NATIVE_FAILED: unexpected exception");
    }
}
