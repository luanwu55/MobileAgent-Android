// JNI bridge: on-device vision-language inference via llama.cpp + libmtmd.

#include <jni.h>
#include <android/log.h>

#include <chrono>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdarg>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "chat.h"

#include <exception>
#include <memory>
#include <utility>

#define LOG_TAG "vlmjni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using NativeClock = std::chrono::steady_clock;

static long long elapsedMs(NativeClock::time_point start) {
    return (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
            NativeClock::now() - start).count();
}

/**
 * JNI diagnostic callback.
 *
 * The callback is invoked only at major stages and periodically during
 * generation. Kotlin buffers messages in memory; no file I/O occurs here.
 */
struct NativeDiag {
    JNIEnv * env = nullptr;
    jobject callback = nullptr;
    jclass callbackClass = nullptr;
    jmethodID method = nullptr;
    bool enabled = false;

    NativeDiag(JNIEnv * e, jobject cb) : env(e), callback(cb) {
        if (!env || !callback) return;

        callbackClass = env->GetObjectClass(callback);
        if (!callbackClass) {
            clearException();
            return;
        }

        method = env->GetMethodID(
                callbackClass,
                "onDiagnostic",
                "(Ljava/lang/String;)V");

        if (!method) {
            clearException();
            return;
        }

        enabled = true;
    }

    void clearException() {
        if (env && env->ExceptionCheck()) {
            env->ExceptionClear();
        }
    }

    void emit(const char * message) {
        LOGI("%s", message);

        if (!enabled) return;

        jstring value = env->NewStringUTF(message);
        if (!value) {
            clearException();
            enabled = false;
            return;
        }

        env->CallVoidMethod(callback, method, value);
        env->DeleteLocalRef(value);

        if (env->ExceptionCheck()) {
            env->ExceptionClear();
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

        if (!enabled) return;

        jstring value = env->NewStringUTF(buffer);
        if (!value) {
            clearException();
            enabled = false;
            return;
        }

        env->CallVoidMethod(callback, method, value);
        env->DeleteLocalRef(value);

        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            enabled = false;
        }
    }

    ~NativeDiag() {
        if (env && callbackClass) {
            env->DeleteLocalRef(callbackClass);
        }
    }
};

struct VlmContext {
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;
    int n_threads = 4;
};

extern "C" JNIEXPORT jlong JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeInit(
        JNIEnv * env, jobject /*thiz*/,
        jstring jModelPath, jstring jMmprojPath, jint nThreads, jint nCtx) {

    LOGI("DIAG JNI_INIT_NATIVE_START");

    const char * modelPath = env->GetStringUTFChars(jModelPath, nullptr);
    const char * mmprojPath = env->GetStringUTFChars(jMmprojPath, nullptr);

    if (!modelPath || !mmprojPath) {
        if (modelPath) env->ReleaseStringUTFChars(jModelPath, modelPath);
        if (mmprojPath) env->ReleaseStringUTFChars(jMmprojPath, mmprojPath);
        LOGE("DIAG JNI_INIT_STRING_FAILED");
        return 0;
    }

    auto cleanup_strings = [&]() {
        env->ReleaseStringUTFChars(jModelPath, modelPath);
        env->ReleaseStringUTFChars(jMmprojPath, mmprojPath);
    };

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(modelPath, mparams);
    if (!model) {
        LOGE("failed to load model: %s", modelPath);
        cleanup_strings();
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) nCtx;
    cparams.n_batch = 512;
    cparams.n_threads = nThreads;
    cparams.n_threads_batch = nThreads;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        LOGE("failed to create llama context");
        llama_model_free(model);
        cleanup_strings();
        return 0;
    }

    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = false;
    mp.n_threads = nThreads;
    mp.print_timings = false;

    mtmd_context * mctx = mtmd_init_from_file(mmprojPath, model, mp);
    if (!mctx) {
        LOGE("failed to init mtmd from: %s", mmprojPath);
        llama_free(lctx);
        llama_model_free(model);
        cleanup_strings();
        return 0;
    }

    cleanup_strings();

    auto * vlm = new VlmContext();
    vlm->model = model;
    vlm->lctx = lctx;
    vlm->mctx = mctx;
    vlm->n_threads = nThreads;

    LOGI("DIAG JNI_INIT_NATIVE_END n_ctx=%d threads=%d", nCtx, nThreads);
    return reinterpret_cast<jlong>(vlm);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativePredict(
        JNIEnv * env, jobject /*thiz*/,
        jlong handle,
        jstring jPrompt,
        jobjectArray jImages,
        jint maxTokens,
        jobject diagnosticCallback) {

    const auto tStart = NativeClock::now();
    NativeDiag diag(env, diagnosticCallback);

    auto * vlm = reinterpret_cast<VlmContext *>(handle);

    if (!vlm) {
        diag.errorf("DIAG CPP_INVALID_HANDLE");
        return env->NewStringUTF("");
    }

    const int nImg = jImages ? env->GetArrayLength(jImages) : 0;

    diag.emitf(
            "DIAG CPP_PREDICT_START images=%d maxTokens=%d",
            nImg, (int) maxTokens);

    // 1. Clear KV cache.
    auto t = NativeClock::now();
    diag.emit("DIAG CPP_KV_CLEAR_START");

    llama_memory_clear(llama_get_memory(vlm->lctx), true);

    diag.emitf(
            "DIAG CPP_KV_CLEAR_END elapsed_ms=%lld",
            elapsedMs(t));

    // 2. Read prompt.
    const char * promptC = env->GetStringUTFChars(jPrompt, nullptr);

    if (!promptC) {
        diag.errorf("DIAG CPP_PROMPT_STRING_FAILED");
        return env->NewStringUTF("");
    }

    std::string prompt(promptC);
    env->ReleaseStringUTFChars(jPrompt, promptC);

    diag.emitf(
            "DIAG CPP_PROMPT_READY chars=%d",
            (int) prompt.size());

    // 3. Decode images.
    std::vector<mtmd_bitmap *> bitmaps;
    int decodedImages = 0;

    t = NativeClock::now();
    diag.emitf("DIAG CPP_IMAGE_DECODE_START count=%d", nImg);

    for (int i = 0; i < nImg; i++) {
        auto arr = (jbyteArray) env->GetObjectArrayElement(jImages, i);

        if (!arr) {
            diag.errorf("DIAG CPP_IMAGE_NULL index=%d", i);
            continue;
        }

        jsize len = env->GetArrayLength(arr);
        jbyte * buf = env->GetByteArrayElements(arr, nullptr);

        if (!buf || len <= 0) {
            diag.errorf(
                    "DIAG CPP_IMAGE_BUFFER_INVALID index=%d bytes=%d",
                    i, (int) len);

            if (buf) {
                env->ReleaseByteArrayElements(arr, buf, JNI_ABORT);
            }

            env->DeleteLocalRef(arr);
            continue;
        }

        auto tImage = NativeClock::now();

        diag.emitf(
                "DIAG CPP_IMAGE_DECODE_ONE_START index=%d bytes=%d",
                i, (int) len);

        mtmd_bitmap * bmp = mtmd_helper_bitmap_init_from_buf(
                vlm->mctx,
                (const unsigned char *) buf,
                (size_t) len);

        env->ReleaseByteArrayElements(arr, buf, JNI_ABORT);
        env->DeleteLocalRef(arr);

        if (bmp) {
            bitmaps.push_back(bmp);
            decodedImages++;

            diag.emitf(
                    "DIAG CPP_IMAGE_DECODE_ONE_END index=%d success=1 elapsed_ms=%lld",
                    i, elapsedMs(tImage));
        } else {
            diag.errorf(
                    "DIAG CPP_IMAGE_DECODE_ONE_END index=%d success=0 elapsed_ms=%lld",
                    i, elapsedMs(tImage));
        }
    }

    diag.emitf(
            "DIAG CPP_IMAGE_DECODE_END decoded=%d total=%d elapsed_ms=%lld",
            decodedImages, nImg, elapsedMs(t));

    // 4. Ensure one media marker per decoded image.
    const std::string marker = mtmd_default_marker();
    size_t markerCount = 0;

    for (size_t pos = 0;
         (pos = prompt.find(marker, pos)) != std::string::npos;
         pos += marker.size()) {
        markerCount++;
    }

    diag.emitf(
            "DIAG CPP_MEDIA_MARKERS prompt=%d images=%d",
            (int) markerCount, decodedImages);

    if (markerCount < bitmaps.size()) {
        std::string prefix;

        for (size_t i = markerCount; i < bitmaps.size(); i++) {
            prefix += marker + "\n";
        }

        prompt = prefix + prompt;
    }

    // 5. Tokenize visual + text input.
    mtmd_input_text text;
    text.text = prompt.c_str();
    text.add_special = true;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();

    if (!chunks) {
        diag.errorf("DIAG CPP_CHUNKS_INIT_FAILED");

        for (auto * b : bitmaps) {
            mtmd_bitmap_free(b);
        }

        return env->NewStringUTF("");
    }

    t = NativeClock::now();

    diag.emitf(
            "DIAG CPP_TOKENIZE_START images=%d prompt_chars=%d",
            decodedImages, (int) prompt.size());

    int32_t rc = mtmd_tokenize(
            vlm->mctx,
            chunks,
            &text,
            (const mtmd_bitmap **) bitmaps.data(),
            bitmaps.size());

    diag.emitf(
            "DIAG CPP_TOKENIZE_END rc=%d elapsed_ms=%lld",
            rc, elapsedMs(t));

    if (rc != 0) {
        diag.errorf("DIAG CPP_TOKENIZE_FAILED rc=%d", rc);

        mtmd_input_chunks_free(chunks);

        for (auto * b : bitmaps) {
            mtmd_bitmap_free(b);
        }

        diag.emitf(
                "DIAG CPP_PREDICT_END reason=tokenize_error total_elapsed_ms=%lld",
                elapsedMs(tStart));

        return env->NewStringUTF("");
    }

    // 6. Visual + text prefill with per-chunk diagnostics.
    llama_pos n_past = 0;

    t = NativeClock::now();
    diag.emit("DIAG CPP_PREFILL_START");

    int32_t ev = 0;
    const size_t chunkCount = mtmd_input_chunks_size(chunks);

    diag.emitf(
            "DIAG CPP_PREFILL_CHUNKS count=%zu",
            chunkCount);

    for (size_t i = 0; i < chunkCount; i++) {
        const mtmd_input_chunk * chunk =
                mtmd_input_chunks_get(chunks, i);

        const auto chunkType = mtmd_input_chunk_get_type(chunk);
        const size_t tokenCount =
                mtmd_input_chunk_get_n_tokens(chunk);
        const llama_pos positionCount =
                mtmd_input_chunk_get_n_pos(chunk);

        const char * typeName = "unknown";

        if (chunkType == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            typeName = "text";
        } else if (chunkType == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            typeName = "image";
        } else if (chunkType == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            typeName = "audio";
        }

        diag.emitf(
                "DIAG PREFILL_CHUNK_START index=%zu type=%s tokens=%zu positions=%lld n_past=%lld",
                i,
                typeName,
                tokenCount,
                (long long) positionCount,
                (long long) n_past);

        llama_pos nextPast = n_past;
        const bool logitsLast = (i == chunkCount - 1);

        if (chunkType == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            auto tText = NativeClock::now();

            diag.emitf(
                    "DIAG TEXT_PREFILL_START index=%zu tokens=%zu",
                    i,
                    tokenCount);

            ev = mtmd_helper_eval_chunk_single(
                    vlm->mctx,
                    vlm->lctx,
                    chunk,
                    n_past,
                    0,
                    512,
                    logitsLast,
                    &nextPast);

            diag.emitf(
                    "DIAG TEXT_PREFILL_END index=%zu rc=%d elapsed_ms=%lld",
                    i,
                    ev,
                    elapsedMs(tText));

        } else if (
                chunkType == MTMD_INPUT_CHUNK_TYPE_IMAGE ||
                chunkType == MTMD_INPUT_CHUNK_TYPE_AUDIO) {

            auto tEncode = NativeClock::now();

            diag.emitf(
                    "DIAG VISUAL_ENCODE_START index=%zu type=%s tokens=%zu",
                    i,
                    typeName,
                    tokenCount);

            ev = mtmd_encode_chunk(vlm->mctx, chunk);

            diag.emitf(
                    "DIAG VISUAL_ENCODE_END index=%zu rc=%d elapsed_ms=%lld",
                    i,
                    ev,
                    elapsedMs(tEncode));

            if (ev == 0) {
                float * embd = mtmd_get_output_embd(vlm->mctx);

                auto tDecode = NativeClock::now();

                diag.emitf(
                        "DIAG VISUAL_DECODE_START index=%zu tokens=%zu",
                        i,
                        tokenCount);

                ev = mtmd_helper_decode_image_chunk(
                        vlm->mctx,
                        vlm->lctx,
                        chunk,
                        embd,
                        n_past,
                        0,
                        512,
                        &nextPast);

                diag.emitf(
                        "DIAG VISUAL_DECODE_END index=%zu rc=%d elapsed_ms=%lld",
                        i,
                        ev,
                        elapsedMs(tDecode));
            }

        } else {
            ev = -1;
            diag.errorf(
                    "DIAG PREFILL_UNSUPPORTED_CHUNK index=%zu",
                    i);
        }

        if (ev != 0) {
            diag.errorf(
                    "DIAG PREFILL_CHUNK_FAILED index=%zu type=%s rc=%d",
                    i,
                    typeName,
                    ev);
            break;
        }

        n_past = nextPast;

        diag.emitf(
                "DIAG PREFILL_CHUNK_END index=%zu n_past=%lld",
                i,
                (long long) n_past);
    }

    diag.emitf(
            "DIAG CPP_PREFILL_END rc=%d n_past=%d elapsed_ms=%lld",
            ev,
            (int) n_past,
            elapsedMs(t));

    mtmd_input_chunks_free(chunks);

    for (auto * b : bitmaps) {
        mtmd_bitmap_free(b);
    }

    if (ev != 0) {
        diag.errorf("DIAG CPP_PREFILL_FAILED rc=%d", ev);

        diag.emitf(
                "DIAG CPP_PREDICT_END reason=prefill_error total_elapsed_ms=%lld",
                elapsedMs(tStart));

        return env->NewStringUTF("");
    }

    diag.emitf(
            "DIAG CPP_PREFILL_CONTEXT n_past=%d n_ctx=%d",
            (int) n_past,
            (int) llama_n_ctx(vlm->lctx));

    // 7. Original sampler chain. Parameters intentionally unchanged.
    const llama_vocab * vocab = llama_model_get_vocab(vlm->model);

    llama_sampler * smpl = llama_sampler_chain_init(
            llama_sampler_chain_default_params());

    llama_sampler_chain_add(
            smpl,
            llama_sampler_init_penalties(64, 1.05f, 0.0f, 0.0f));

    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(100));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.8f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string result;

    llama_batch batch = llama_batch_init(1, 0, 1);

    int generated = 0;
    int sampled = 0;

    long long sampleTotalMs = 0;
    long long decodeTotalMs = 0;

    std::string endReason = "max_tokens";

    t = NativeClock::now();

    diag.emitf(
            "DIAG CPP_GENERATION_START maxTokens=%d",
            (int) maxTokens);

    // 8. Generate tokens.
    while (generated < maxTokens) {
        auto tSample = NativeClock::now();

        const llama_token id = llama_sampler_sample(
                smpl,
                vlm->lctx,
                -1);

        const long long sampleMs = elapsedMs(tSample);
        sampleTotalMs += sampleMs;
        sampled++;

        if (llama_vocab_is_eog(vocab, id)) {
            endReason = "eog";

            diag.emitf(
                    "DIAG CPP_GENERATION_EOG generated=%d sampled=%d",
                    generated, sampled);

            break;
        }

        char piece[256];

        const int n = llama_token_to_piece(
                vocab,
                id,
                piece,
                sizeof(piece),
                0,
                true);

        if (n > 0) {
            result.append(piece, n);
        }

        // Feed sampled token back. Original behavior retained.
        batch.n_tokens = 1;
        batch.token[0] = id;
        batch.pos[0] = n_past++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;

        auto tDecode = NativeClock::now();

        int decodeRc = llama_decode(vlm->lctx, batch);

        const long long decodeMs = elapsedMs(tDecode);
        decodeTotalMs += decodeMs;

        if (decodeRc != 0) {
            endReason = "decode_error";

            diag.errorf(
                    "DIAG CPP_DECODE_FAILED generated=%d sampled=%d rc=%d elapsed_ms=%lld",
                    generated, sampled, decodeRc, decodeMs);

            break;
        }

        generated++;

        // Report progress every 64 successfully decoded tokens.
        if (generated % 64 == 0) {
            diag.emitf(
                    "DIAG CPP_GENERATION_PROGRESS generated=%d sampled=%d result_chars=%d sample_total_ms=%lld decode_total_ms=%lld elapsed_ms=%lld",
                    generated,
                    sampled,
                    (int) result.size(),
                    sampleTotalMs,
                    decodeTotalMs,
                    elapsedMs(t));
        }
    }

    llama_batch_free(batch);
    llama_sampler_free(smpl);

    diag.emitf(
            "DIAG CPP_GENERATION_END generated=%d sampled=%d result_chars=%d elapsed_ms=%lld end_reason=%s sample_total_ms=%lld decode_total_ms=%lld",
            generated,
            sampled,
            (int) result.size(),
            elapsedMs(t),
            endReason.c_str(),
            sampleTotalMs,
            decodeTotalMs);

    diag.emitf(
            "DIAG CPP_PREDICT_END total_elapsed_ms=%lld",
            elapsedMs(tStart));

    return env->NewStringUTF(result.c_str());
}

// Text-only latency benchmark. Returns { ttftMicros, decodeMicros, nTokens }.
extern "C" JNIEXPORT jlongArray JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeBenchmark(
        JNIEnv * env, jobject /*thiz*/,
        jlong handle, jstring jPrompt, jint maxTokens) {

    using clock = std::chrono::steady_clock;

    auto makeResult = [&](jlong a, jlong b, jlong c) -> jlongArray {
        jlong arr[3] = {a, b, c};
        jlongArray r = env->NewLongArray(3);
        env->SetLongArrayRegion(r, 0, 3, arr);
        return r;
    };

    auto * vlm = reinterpret_cast<VlmContext *>(handle);

    if (!vlm) {
        return makeResult(0, 0, 0);
    }

    llama_memory_clear(llama_get_memory(vlm->lctx), true);

    const char * pc = env->GetStringUTFChars(jPrompt, nullptr);

    if (!pc) {
        return makeResult(0, 0, 0);
    }

    std::string prompt(pc);
    env->ReleaseStringUTFChars(jPrompt, pc);

    const auto t0 = clock::now();

    mtmd_input_text text;
    text.text = prompt.c_str();
    text.add_special = true;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();

    if (!chunks) {
        return makeResult(0, 0, 0);
    }

    if (mtmd_tokenize(vlm->mctx, chunks, &text, nullptr, 0) != 0) {
        mtmd_input_chunks_free(chunks);
        return makeResult(0, 0, 0);
    }

    llama_pos n_past = 0;

    int32_t ev = mtmd_helper_eval_chunks(
            vlm->mctx,
            vlm->lctx,
            chunks,
            0,
            0,
            512,
            true,
            &n_past);

    mtmd_input_chunks_free(chunks);

    if (ev != 0) {
        return makeResult(0, 0, 0);
    }

    const llama_vocab * vocab = llama_model_get_vocab(vlm->model);

    llama_sampler * smpl = llama_sampler_chain_init(
            llama_sampler_chain_default_params());

    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch batch = llama_batch_init(1, 0, 1);

    jlong ttftUs = 0;
    jlong decodeUs = 0;

    int generated = 0;
    clock::time_point tPrev = t0;

    while (generated < maxTokens) {
        llama_token id = llama_sampler_sample(smpl, vlm->lctx, -1);

        auto now = clock::now();

        if (generated == 0) {
            ttftUs = (jlong) std::chrono::duration_cast<std::chrono::microseconds>(
                    now - t0).count();
        } else {
            decodeUs += (jlong) std::chrono::duration_cast<std::chrono::microseconds>(
                    now - tPrev).count();
        }

        tPrev = now;
        generated++;

        batch.n_tokens = 1;
        batch.token[0] = id;
        batch.pos[0] = n_past++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;

        if (llama_decode(vlm->lctx, batch) != 0) {
            break;
        }
    }

    llama_batch_free(batch);
    llama_sampler_free(smpl);

    return makeResult(ttftUs, decodeUs, (jlong) generated);
}

extern "C" JNIEXPORT void JNICALL
Java_com_mobileagent_app_api_LlamaVlmEngine_nativeFree(
        JNIEnv * /*env*/, jobject /*thiz*/, jlong handle) {

    auto * vlm = reinterpret_cast<VlmContext *>(handle);

    if (!vlm) return;

    if (vlm->mctx) mtmd_free(vlm->mctx);
    if (vlm->lctx) llama_free(vlm->lctx);
    if (vlm->model) llama_model_free(vlm->model);

    delete vlm;
}
