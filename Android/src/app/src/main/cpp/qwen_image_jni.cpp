// JNI bridge between OlliteRT's QwenImageNative (Kotlin) and stable-diffusion.cpp.
//
// One call = one text-to-image generation:
//   create context (diffusion GGUF + Qwen3-VL-8B GGUF + Qwen-Image-2.1 VAE)
//   -> register progress callback -> generate with the opt-based C API
//   -> copy the packed U8 result image into a packed RGB byte array.

#include <jni.h>
#include <android/log.h>

#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "stable-diffusion.h"

#define LOG_TAG "OlliteRT.QwenImage"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

JavaVM* g_vm = nullptr;

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
  g_vm = vm;
  return JNI_VERSION_1_6;
}

/** UTF-16 (Java) -> UTF-8, surrogate pairs included (prompts may contain emoji). */
std::string jstringToUtf8(JNIEnv* env, jstring value) {
  if (value == nullptr) return {};
  const jsize length = env->GetStringLength(value);
  const jchar* chars = env->GetStringChars(value, nullptr);
  if (chars == nullptr) return {};
  std::string out;
  out.reserve(static_cast<size_t>(length));
  for (jsize i = 0; i < length; ++i) {
    uint32_t cp = chars[i];
    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < length) {
      const uint32_t low = chars[i + 1];
      if (low >= 0xDC00 && low <= 0xDFFF) {
        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
        ++i;
      }
    }
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  env->ReleaseStringChars(value, chars);
  return out;
}

std::string lastError(const char* fallback) {
  const char* err = sd_get_last_error();
  return (err != nullptr && err[0] != '\0') ? std::string(err) : std::string(fallback);
}

struct ProgressBridge {
  jobject listener = nullptr;   // global ref, owned by generate()
  jmethodID onProgress = nullptr;
};

void onProgress(const sd_generation_progress_t* progress, void* userdata) {
  auto* bridge = static_cast<ProgressBridge*>(userdata);
  if (bridge == nullptr || bridge->listener == nullptr || g_vm == nullptr) return;
  JNIEnv* env = nullptr;
  bool attached = false;
  if (g_vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    if (g_vm->AttachCurrentThread(&env, nullptr) != JNI_OK) return;
    attached = true;
  }
  const char* stage = (progress != nullptr && progress->stage != nullptr) ? progress->stage : "";
  jstring jstage = env->NewStringUTF(stage);
  if (jstage != nullptr) {
    const int64_t completed = progress != nullptr ? progress->completed : 0;
    const int64_t total = progress != nullptr ? progress->total : 0;
    env->CallVoidMethod(
        bridge->listener, bridge->onProgress, jstage,
        static_cast<jint>(completed > INT32_MAX ? INT32_MAX : (completed < 0 ? 0 : completed)),
        static_cast<jint>(total > INT32_MAX ? INT32_MAX : (total < 0 ? 0 : total)));
    env->DeleteLocalRef(jstage);
  }
  if (env->ExceptionCheck()) env->ExceptionClear();
  if (attached) g_vm->DetachCurrentThread();
}

void check(sd_status_t status, const char* what) {
  if (status != SD_STATUS_OK) {
    throw std::runtime_error(std::string(what) + ": " + lastError("stable-diffusion.cpp error"));
  }
}

struct GenContext {
  sd_ctx_t* ctx = nullptr;
  sd_img_gen_opt_t* opts = nullptr;
  sd_result_t* result = nullptr;
  ProgressBridge bridge;

  ~GenContext() {
    if (result != nullptr) sd_result_free(result);
    if (opts != nullptr) sd_opt_free(opts);
    if (ctx != nullptr) sd_ctx_free(ctx);
  }
};

}  // namespace

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_ollitert_llm_server_imagegen_QwenImageNative_generate(
    JNIEnv* env, jobject /*thiz*/,
    jstring diffusionModelPath, jstring vaePath, jstring textEncoderPath,
    jstring prompt, jstring negativePrompt,
    jint width, jint height, jint steps, jfloat cfgScale, jlong seed, jint threads,
    jobject listener) {
  std::string diffusion = jstringToUtf8(env, diffusionModelPath);
  std::string vae = jstringToUtf8(env, vaePath);
  std::string encoder = jstringToUtf8(env, textEncoderPath);
  std::string positive = jstringToUtf8(env, prompt);
  std::string negative = jstringToUtf8(env, negativePrompt);

  try {
    if (diffusion.empty() || vae.empty() || encoder.empty()) {
      throw std::runtime_error("diffusion model, VAE and text encoder paths are required");
    }
    if (width <= 0 || height <= 0 || width % 32 != 0 || height % 32 != 0) {
      throw std::runtime_error("width and height must be positive multiples of 32");
    }
    if (steps < 1) throw std::runtime_error("steps must be >= 1");

    GenContext gc;

    if (listener != nullptr) {
      jclass listenerClass = env->GetObjectClass(listener);
      gc.bridge.onProgress = env->GetMethodID(listenerClass, "onProgress", "(Ljava/lang/String;II)V");
      env->DeleteLocalRef(listenerClass);
      if (gc.bridge.onProgress == nullptr) {
        env->ExceptionClear();
        throw std::runtime_error("progress listener is missing onProgress(String, int, int)");
      }
      gc.bridge.listener = env->NewGlobalRef(listener);
      if (gc.bridge.listener == nullptr) throw std::runtime_error("out of memory creating listener ref");
    }
    struct ListenerGuard {
      JNIEnv* env;
      jobject ref;
      ~ListenerGuard() {
        if (ref != nullptr) env->DeleteGlobalRef(ref);
      }
    } listenerGuard{env, gc.bridge.listener};

    // ── context options ──────────────────────────────────────────────────
    sd_ctx_opt_t* ctxOpt = sd_ctx_opt_create();
    if (ctxOpt == nullptr) throw std::runtime_error("cannot allocate context options");
    struct CtxOptGuard {
      sd_ctx_opt_t* opt;
      ~CtxOptGuard() { if (opt != nullptr) sd_opt_free(opt); }
    } ctxOptGuard{ctxOpt};

    check(sd_opt_set_string(ctxOpt, "diffusion_model_path", diffusion.c_str()), "diffusion_model_path");
    check(sd_opt_set_string(ctxOpt, "vae_path", vae.c_str()), "vae_path");
    check(sd_opt_set_string(ctxOpt, "llm_path", encoder.c_str()), "llm_path");
    check(sd_opt_set_int(ctxOpt, "n_threads", threads > 0 ? threads : 4), "n_threads");
    // Optional memory tuning: an older/newer engine build may not know these keys, so
    // never fail the request over them — keep the engine default instead.
    if (sd_opt_set_string(ctxOpt, "model_args", "qwen_image_2_1_prefix_cache_type=q8_0") != SD_STATUS_OK) {
      LOGI("model_args prefix-cache hint ignored: %s", lastError("unsupported").c_str());
    }
    if (sd_opt_set_bool(ctxOpt, "diffusion_flash_attn", true) != SD_STATUS_OK) {
      LOGI("diffusion_flash_attn hint ignored: %s", lastError("unsupported").c_str());
    }
    check(sd_opt_set_bool(ctxOpt, "eager_load", false), "eager_load");
    // Phones cannot hold the denoiser (~4.2 GB) and the Qwen3-VL encoder (~5 GB) at
    // once: release each component after its last use inside the run, so the peak is
    // one component instead of their sum. We recreate the context per request anyway.
    check(sd_opt_set_bool(ctxOpt, "run_once", true), "run_once");
    check(sd_ctx_create(ctxOpt, &gc.ctx), "loading model context");

    // ── progress ─────────────────────────────────────────────────────────
    if (gc.bridge.listener != nullptr) {
      sd_progress_options_t progressOptions{};
      progressOptions.console_progress = false;
      progressOptions.preview.mode = "none";
      progressOptions.preview.interval = 1;
      progressOptions.preview.denoised = false;
      progressOptions.preview.noisy = false;
      check(sd_ctx_set_progress_callback(gc.ctx, onProgress, &gc.bridge, &progressOptions),
            "progress callback");
    }

    // ── generation options ───────────────────────────────────────────────
    gc.opts = sd_img_gen_opt_create();
    if (gc.opts == nullptr) throw std::runtime_error("cannot allocate generation options");
    check(sd_opt_set_string(gc.opts, "prompt", positive.c_str()), "prompt");
    check(sd_opt_set_string(gc.opts, "negative_prompt", negative.c_str()), "negative_prompt");
    check(sd_opt_set_int(gc.opts, "width", width), "width");
    check(sd_opt_set_int(gc.opts, "height", height), "height");
    check(sd_opt_set_int(gc.opts, "seed", static_cast<int64_t>(seed)), "seed");
    check(sd_opt_set_int(gc.opts, "sample.steps", steps), "sample.steps");
    check(sd_opt_set_string(gc.opts, "sample.method", "euler"), "sample.method");
    check(sd_opt_set_float(gc.opts, "sample.guidance.txt_cfg", cfgScale), "sample.guidance.txt_cfg");

    LOGI("generating %dx%d, steps=%d, cfg=%.2f, seed=%lld, threads=%d",
         width, height, steps, static_cast<double>(cfgScale),
         static_cast<long long>(seed), threads);

    check(sd_generate_image(gc.ctx, gc.opts, &gc.result), "image generation");

    // ── read the result image (packed U8, metadata shape [C, W, H]) ──────
    if (sd_result_get_image_count(gc.result) < 1) {
      throw std::runtime_error("stable-diffusion.cpp returned no image");
    }
    const sd_tensor_t* image = sd_result_get_image(gc.result, 0);
    if (image == nullptr) throw std::runtime_error("result image is missing");
    if (sd_tensor_type(image) != SD_TENSOR_U8) {
      throw std::runtime_error("unexpected result tensor type (expected U8 pixels)");
    }
    if (sd_tensor_rank(image) != 3) {
      throw std::runtime_error("unexpected result tensor rank (expected [C, W, H])");
    }
    const int64_t channels = sd_tensor_dim(image, 0);
    const int64_t outW = sd_tensor_dim(image, 1);
    const int64_t outH = sd_tensor_dim(image, 2);
    if (outW != width || outH != height) {
      throw std::runtime_error("result image size " + std::to_string(outW) + "x" + std::to_string(outH) +
                               " does not match requested " + std::to_string(width) + "x" + std::to_string(height));
    }
    if (channels < 3 || channels > 4) {
      throw std::runtime_error("unsupported result channel count: " + std::to_string(channels));
    }
    const uint8_t* pixels = static_cast<const uint8_t*>(sd_tensor_data(image));
    if (pixels == nullptr) throw std::runtime_error("result image pixels are missing");

    // Pixels are packed HWC (RGBA/RGB rows); drop the alpha channel when present.
    const size_t count = static_cast<size_t>(outW) * static_cast<size_t>(outH);
    std::vector<uint8_t> rgb(count * 3);
    for (size_t i = 0; i < count; ++i) {
      rgb[i * 3 + 0] = pixels[i * channels + 0];
      rgb[i * 3 + 1] = pixels[i * channels + 1];
      rgb[i * 3 + 2] = pixels[i * channels + 2];
    }

    jbyteArray out = env->NewByteArray(static_cast<jsize>(rgb.size()));
    if (out == nullptr) throw std::runtime_error("out of memory allocating result image");
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(rgb.size()),
                            reinterpret_cast<const jbyte*>(rgb.data()));
    return out;
  } catch (const std::bad_alloc&) {
    jclass cls = env->FindClass("java/lang/OutOfMemoryError");
    if (cls != nullptr) env->ThrowNew(cls, "native image generation ran out of memory");
    return nullptr;
  } catch (const std::exception& e) {
    LOGE("generation failed: %s", e.what());
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, e.what());
    return nullptr;
  } catch (...) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, "unknown native error");
    return nullptr;
  }
}
