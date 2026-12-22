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

/** One required component of an image backend, with the file that was found (if any). */
data class ImageComponentState(
  val id: String,          // "diffusion" | "text_encoder" | "vae"
  val fileName: String?,
  val present: Boolean,
)

/**
 * Snapshot of what the in-app image generation screen needs to show: which backends
 * are installed, which components are missing, and where the model files live.
 *
 * The HTTP server already refuses to generate when files are missing; this snapshot
 * lets the UI explain the same state up front instead of letting the user wait for
 * a 503 round trip.
 */
class ImageModelStatus(
  val qwenDir: String,
  val qwenNativeAvailable: Boolean,
  val qwenComponents: List<ImageComponentState>,
  val bonsaiDir: String,
  val bonsaiAssetsAvailable: Boolean,
  val bonsaiDeclaredSizes: List<Int>,
  val bonsaiReadySizes: List<Int>,
  val bonsaiMissingFiles: List<String>,
) {
  val qwenReady: Boolean
    get() = qwenNativeAvailable && qwenComponents.isNotEmpty() && qwenComponents.all { it.present }

  val qwenInstalled: Boolean
    get() = qwenComponents.any { it.present }

  val qwenMissingComponents: List<ImageComponentState>
    get() = qwenComponents.filter { !it.present }

  val bonsaiReady: Boolean
    get() = bonsaiReadySizes.isNotEmpty()

  val anyReady: Boolean
    get() = qwenReady || bonsaiReady

  /** Backend the server's `model=auto` would pick (Bonsai first when its graphs exist). */
  val autoPrefersQwen: Boolean
    get() = !bonsaiReady && qwenReady
}

object ImageModelStatusReader {

  fun read(context: Context): ImageModelStatus {
    val qwenDir = QwenImageModels.modelDir(context)
    val qwen = QwenImageModels.discover(qwenDir)
    val qwenComponents = listOf(
      ImageComponentState("diffusion", qwen.diffusionModel?.name, qwen.diffusionModel != null),
      ImageComponentState("text_encoder", qwen.textEncoder?.name, qwen.textEncoder != null),
      ImageComponentState("vae", qwen.vae?.name, qwen.vae != null),
    )

    val bonsaiDir = BonsaiModels.modelDir(context)
    val meta = BonsaiModels.loadMeta(context)
    val tokenizerAvailable = BonsaiModels.loadTokenizer(context) != null
    val declared = meta?.let { runCatching { BonsaiModels.declaredSizes(it) }.getOrDefault(emptyList()) }
      ?: emptyList()
    val ready = if (meta != null && tokenizerAvailable) {
      runCatching { BonsaiPipeline.readySizes(bonsaiDir, meta) }.getOrDefault(emptyList())
    } else {
      emptyList()
    }
    val missing = if (meta != null) {
      runCatching { BonsaiPipeline.missingFiles(bonsaiDir, meta) }.getOrDefault(emptyList())
    } else {
      emptyList()
    }

    return ImageModelStatus(
      qwenDir = qwenDir.absolutePath,
      qwenNativeAvailable = QwenImagePipeline.nativeAvailable,
      qwenComponents = qwenComponents,
      bonsaiDir = bonsaiDir.absolutePath,
      bonsaiAssetsAvailable = meta != null && tokenizerAvailable,
      bonsaiDeclaredSizes = declared,
      bonsaiReadySizes = ready,
      bonsaiMissingFiles = missing,
    )
  }
}
