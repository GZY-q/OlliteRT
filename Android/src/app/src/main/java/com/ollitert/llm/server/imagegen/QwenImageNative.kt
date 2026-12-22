/*
 * Copyright 2026 @NightMean (https://github.com/NightMean)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.ollitert.llm.server.imagegen

/**
 * JNI entry point for the stable-diffusion.cpp backend (`libqwen_image.so`).
 *
 * Stable-diffusion.cpp is a C++ diffusion engine that natively supports the
 * Qwen-Image-2.1 GGUF denoiser (architecture `qwen_image21`) together with a
 * Qwen3-VL-8B GGUF text encoder and a Qwen-Image-2.1 VAE. The JNI method returns
 * packed 8-bit RGB pixels (`width * height * 3`, row-major) or throws an
 * [IllegalStateException] carrying the engine's last error.
 */
internal object QwenImageNative {

  /** False when this APK was assembled without the native library (e.g. a unit-test JVM). */
  val isAvailable: Boolean = try {
    System.loadLibrary("qwen_image")
    true
  } catch (_: UnsatisfiedLinkError) {
    false
  }

  /** Progress callback: `stage` is a stable-diffusion.cpp stage name ("loading", "sampling", ...). */
  fun interface ProgressListener {
    fun onProgress(stage: String, completed: Int, total: Int)
  }

  /**
   * Runs one text-to-image generation. Blocking native call (minutes on a phone CPU);
   * call from an IO thread with the LLM engine released.
   */
  external fun generate(
    diffusionModelPath: String,
    vaePath: String,
    textEncoderPath: String,
    prompt: String,
    negativePrompt: String,
    width: Int,
    height: Int,
    steps: Int,
    cfgScale: Float,
    seed: Long,
    threads: Int,
    listener: ProgressListener?,
  ): ByteArray
}
