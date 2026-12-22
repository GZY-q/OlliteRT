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

import android.content.Context
import android.util.Log
import java.io.File

/**
 * File layout for the Qwen-Image-2.1-Omni GGUF pipeline (stable-diffusion.cpp backend).
 *
 * Unlike the Bonsai LiteRT graphs, this model is a single GGUF denoiser that has to be
 * paired with two companion components from the base Qwen-Image-2.1 release:
 *  - a Qwen3-VL-8B-Instruct text encoder (GGUF),
 *  - the Qwen-Image-2.1 VAE (`qwen_image_2.1_vae_bf16.safetensors`).
 *
 * All three are pushed to the app's external files directory under
 * `image_models/qwen-image-omni/` (ComfyUI-style `diffusion_models/`, `text_encoders/`,
 * `vae/` sub-folders and a flat layout are both accepted, down to a few levels deep).
 * Components are identified by GGUF metadata (`general.architecture`) first and by
 * name heuristics only as a fallback, so a text-encoder GGUF dropped next to the
 * denoiser is never mistaken for it.
 */
object QwenImageModels {

  private const val TAG = "OlliteRT.ImageGen"

  /** Sub-directory of `getExternalFilesDir(null)` that holds the model components. */
  const val MODELS_SUBDIR = "image_models/qwen-image-omni"

  /** Name reported in request logs and error messages. */
  const val DISPLAY_NAME = "Qwen-Image-2.1-Omni"

  /** `general.architecture` written by the Qwen-Image-2.1 GGUF conversions. */
  const val DIFFUSION_ARCH = "qwen_image21"

  /** Square output sizes (px). Qwen-Image-2.1 requires dimensions divisible by 32. */
  const val MIN_SIZE = 256
  const val MAX_SIZE = 1024
  const val SIZE_MULTIPLE = 32
  const val DEFAULT_SIZE = 1024
  val SUGGESTED_SIZES = listOf(512, 768, 1024)

  /** Sampling steps: library default 20, the Omni card recommends 35 (slow on a phone). */
  const val DEFAULT_STEPS = 20
  const val MIN_STEPS = 1
  const val MAX_STEPS = 50
  const val RECOMMENDED_STEPS = 35

  /** True-CFG scale; a space negative prompt keeps guidance active (card: 5.0). */
  const val DEFAULT_CFG_SCALE = 5.0f
  const val MIN_CFG_SCALE = 0f
  const val MAX_CFG_SCALE = 20f
  const val DEFAULT_NEGATIVE_PROMPT = " "

  private const val MAX_SCAN_DEPTH = 4

  /** The three required components plus the optional vision projector for editing. */
  class Components(
    val diffusionModel: File?,
    val textEncoder: File?,
    val vae: File?,
    val visionProjector: File?,
    val ignoredGgufs: List<String> = emptyList(),
  ) {
    val ready: Boolean
      get() = diffusionModel != null && textEncoder != null && vae != null
  }

  /** Directory the user pushes the model components into. */
  fun modelDir(context: Context): File =
    File(context.getExternalFilesDir(null) ?: context.filesDir, MODELS_SUBDIR)

  fun isSupportedSize(size: Int): Boolean =
    size >= MIN_SIZE && size <= MAX_SIZE && size % SIZE_MULTIPLE == 0

  /** True when the GGUF architecture marks a Qwen3-VL text encoder (GGUF LLM conversion). */
  private fun isEncoderArch(arch: String?): Boolean {
    val a = arch?.lowercase()?.trim() ?: return false
    return a.startsWith("qwen3vl") || a.startsWith("qwen3_vl") || a.startsWith("qwen3-vl")
  }

  private fun looksLikeVisionProjector(name: String): Boolean =
    name.contains("mmproj", ignoreCase = true)

  private fun looksLikeEncoderName(name: String): Boolean {
    val n = name.lowercase()
    return n.contains("qwen3vl") || n.contains("qwen3-vl") || n.contains("qwen3_vl") ||
      n.contains("text_encoder") || n.contains("textenc") || n.contains("text-encoder")
  }

  private fun looksLikeDiffusionName(name: String): Boolean {
    val n = name.lowercase()
    val qwenImage = n.contains("qwen-image") || n.contains("qwen_image") || n.contains("qwenimage")
    return (qwenImage || n.contains("omni")) && !n.contains("vae") && !looksLikeEncoderName(name)
  }

  /**
   * Scans [dir] for model components. Never throws on missing/unreadable files; returns
   * a [Components] whose null fields are reported by [missing].
   */
  fun discover(dir: File): Components {
    if (!dir.isDirectory) return Components(null, null, null, null)
    val files = try {
      dir.walkTopDown()
        .maxDepth(MAX_SCAN_DEPTH)
        .filter { it.isFile && !it.name.startsWith(".") }
        .sortedBy { it.absolutePath }
        .toList()
    } catch (e: Exception) {
      Log.w(TAG, "Failed to scan ${dir.absolutePath}", e)
      return Components(null, null, null, null)
    }

    val ggufs = files.filter { it.name.endsWith(".gguf", ignoreCase = true) }
    val safetensors = files.filter { it.name.endsWith(".safetensors", ignoreCase = true) }

    val vision = ggufs.firstOrNull { looksLikeVisionProjector(it.name) }
    val ggufInfo = HashMap<File, GgufHeader.Info?>()
    fun info(f: File) = ggufInfo.getOrPut(f) { GgufHeader.read(f) }

    val encoders = ggufs.filter { f ->
      if (f == vision) return@filter false
      val arch = info(f)?.architecture
      if (arch != null) isEncoderArch(arch) else looksLikeEncoderName(f.name)
    }

    val diffusion = ggufs.filter { f ->
      if (f == vision || f in encoders) return@filter false
      val arch = info(f)?.architecture
      when {
        arch != null -> arch.equals(DIFFUSION_ARCH, ignoreCase = true)
        else -> looksLikeDiffusionName(f.name)
      }
    }.sortedWith(
      compareByDescending<File> { it.name.contains("omni", ignoreCase = true) }
        .thenBy { it.name.lowercase() }
        .thenBy { it.absolutePath }
    )

    fun pickEncoder(): File? = encoders.sortedWith(
      compareByDescending<File> { it.name.contains("8b", ignoreCase = true) }
        .thenBy { it.name.lowercase() }
        .thenBy { it.absolutePath }
    ).firstOrNull()

    val vae = safetensors.filter { f ->
      val n = f.name.lowercase()
      n.contains("vae") && !n.contains("tae")
    }.sortedWith(
      compareByDescending<File> { it.name.contains("qwen", ignoreCase = true) && it.name.contains("2.1") }
        .thenByDescending { it.name.contains("qwen", ignoreCase = true) }
        .thenBy { it.name.lowercase() }
        .thenBy { it.absolutePath }
    ).firstOrNull()

    val ignored = ggufs.filter { it != vision && it !in encoders && it !in diffusion }
      .map { it.name }

    return Components(
      diffusionModel = diffusion.firstOrNull(),
      textEncoder = pickEncoder(),
      vae = vae,
      visionProjector = vision,
      ignoredGgufs = ignored,
    )
  }

  /** Human-readable descriptions of the components that are still missing. */
  fun missing(components: Components): List<String> = buildList {
    if (components.diffusionModel == null) {
      add("diffusion model GGUF (general.architecture=$DIFFUSION_ARCH, e.g. qwen-image-2.1-omni-v0.2-Q4_0.gguf)")
    }
    if (components.textEncoder == null) {
      add("text encoder GGUF (Qwen3-VL-8B-Instruct, e.g. Qwen3VL-8B-Instruct-Q4_K_M.gguf)")
    }
    if (components.vae == null) {
      add("VAE safetensors (Qwen-Image-2.1 VAE, e.g. qwen_image_2.1_vae_bf16.safetensors)")
    }
  }

  /** True when both the components are present and the native backend is built into this APK. */
  fun isReady(components: Components): Boolean = components.ready
}
