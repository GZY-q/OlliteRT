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
 * Qwen-Image-2.1-Omni text-to-image pipeline backed by stable-diffusion.cpp over JNI.
 *
 * The native call loads the diffusion GGUF, the Qwen3-VL-8B text encoder GGUF and the
 * Qwen-Image-2.1 VAE, encodes the prompt, runs the flow-matching sampler and decodes
 * the VAE in one shot. Text conditioning and the sampler live inside stable-diffusion.cpp,
 * so the host only validates files and converts the returned RGB buffer into a PNG.
 */
class QwenImagePipeline(private val components: QwenImageModels.Components) {

  class MissingModels(val files: List<String>) : Exception("missing: $files")
  class GenerationFailed(message: String) : Exception(message)

  /** Stage events delivered on the generating thread as the engine reports them. */
  sealed interface Progress {
    data class Stage(val stage: String, val completed: Int, val total: Int) : Progress
  }

  class Result(
    val rgb: ByteArray,          // width * height * 3, row-major RGB
    val width: Int,
    val height: Int,
    val elapsedMs: Long,
    val files: List<String>,
  )

  companion object {
    /** True when the APK contains the native stable-diffusion.cpp backend. */
    val nativeAvailable: Boolean get() = QwenImageNative.isAvailable

    /** Thread count for the native engine: one per core, capped so big.LITTLE phones stay usable. */
    fun defaultThreads(): Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
  }

  fun generate(
    prompt: String,
    negativePrompt: String = QwenImageModels.DEFAULT_NEGATIVE_PROMPT,
    width: Int = QwenImageModels.DEFAULT_SIZE,
    height: Int = QwenImageModels.DEFAULT_SIZE,
    steps: Int = QwenImageModels.DEFAULT_STEPS,
    cfgScale: Float = QwenImageModels.DEFAULT_CFG_SCALE,
    seed: Long,
    threads: Int = defaultThreads(),
    status: (String) -> Unit = {},
    progress: (Progress) -> Unit = {},
  ): Result {
    require(steps >= 1) { "steps must be >= 1: $steps" }
    require(width > 0 && height > 0) { "dimensions must be positive: ${width}x$height" }
    require(width % QwenImageModels.SIZE_MULTIPLE == 0 && height % QwenImageModels.SIZE_MULTIPLE == 0) {
      "dimensions must be multiples of ${QwenImageModels.SIZE_MULTIPLE}: ${width}x$height"
    }
    val missing = QwenImageModels.missing(components)
    if (missing.isNotEmpty()) throw MissingModels(missing)
    if (!nativeAvailable) {
      throw GenerationFailed("Qwen-Image native backend (libqwen_image.so) is not present in this build")
    }
    val diffusion = components.diffusionModel!!
    val vae = components.vae!!
    val encoder = components.textEncoder!!

    val started = System.nanoTime()
    var lastStage = ""
    var lastLoggedStep = -1
    val listener = QwenImageNative.ProgressListener { stage, completed, total ->
      progress(Progress.Stage(stage, completed, total))
      when {
        stage != lastStage -> {
          lastStage = stage
          status("stage '$stage' ${completed}/${if (total > 0) total.toString() else "?"}")
        }
        stage == "sampling" && completed != lastLoggedStep -> {
          lastLoggedStep = completed
          status("step $completed/${if (total > 0) total.toString() else "?"}")
        }
      }
    }

    val pixels = try {
      QwenImageNative.generate(
        diffusionModelPath = diffusion.absolutePath,
        vaePath = vae.absolutePath,
        textEncoderPath = encoder.absolutePath,
        prompt = prompt,
        negativePrompt = negativePrompt,
        width = width,
        height = height,
        steps = steps,
        cfgScale = cfgScale,
        seed = seed,
        threads = threads,
        listener = listener,
      )
    } catch (e: OutOfMemoryError) {
      throw e
    } catch (e: Throwable) {
      throw GenerationFailed(e.message ?: "stable-diffusion.cpp generation failed")
    }

    val expected = width * height * 3
    if (pixels.size != expected) {
      throw GenerationFailed("native backend returned ${pixels.size} bytes, expected $expected for ${width}x$height")
    }
    val elapsedMs = (System.nanoTime() - started) / 1_000_000
    val files = listOf(diffusion.name, encoder.name, vae.name)
    status("generated ${width}x$height in %.1fs".format(elapsedMs / 1e3))
    return Result(pixels, width, height, elapsedMs, files)
  }
}
