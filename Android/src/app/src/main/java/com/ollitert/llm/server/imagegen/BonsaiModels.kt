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
import org.json.JSONObject
import java.io.File

private const val TAG = "OlliteRT.ImageGen"

/**
 * Locations and small metadata tables for the Bonsai image pipeline.
 *
 * Two halves live in different places on purpose:
 *  - `pipeline_meta.json` + Qwen3 tokenizer tables (`vocab.json`, `merges.txt`) are ~4.5 MB
 *    and ship in the APK assets (`assets/imagegen/bonsai/`, synced from `/image_models/bonsai/`
 *    by the `syncImageGenAssets` Gradle task).
 *  - The `.tflite` graphs are 0.2-2.3 GB each and must NOT sit in the APK. They are pushed to
 *    the app's external files directory under `image_models/bonsai/` and opened by path by
 *    LiteRT, one graph at a time.
 */
object BonsaiModels {

  /** Sub-directory of `getExternalFilesDir(null)` that holds the `.tflite` graphs. */
  const val MODELS_SUBDIR = "image_models/bonsai"

  /** Asset directory holding `pipeline_meta.json`, `vocab.json`, `merges.txt`. */
  const val ASSET_DIR = "imagegen/bonsai"

  /** Name reported in request logs and error messages. */
  const val DISPLAY_NAME = "Bonsai-Image-4B"

  const val DEFAULT_STEPS = 4
  const val MIN_STEPS = 1
  const val MAX_STEPS = 8

  /** Directory the user pushes the `.tflite` graphs into. */
  fun modelDir(context: Context): File =
    File(context.getExternalFilesDir(null) ?: context.filesDir, MODELS_SUBDIR)

  /** Parses `pipeline_meta.json` from assets; null when the APK lacks the synced asset. */
  fun loadMeta(context: Context): JSONObject? = try {
    context.assets.open("$ASSET_DIR/pipeline_meta.json").bufferedReader().use {
      JSONObject(it.readText())
    }
  } catch (e: Exception) {
    Log.w(TAG, "pipeline_meta.json missing from assets", e)
    null
  }

  /** Loads the Qwen3 tokenizer from assets; null when the tables were not synced into the APK. */
  fun loadTokenizer(context: Context): QwenTokenizer? = try {
    context.assets.open("$ASSET_DIR/vocab.json").use { vocab ->
      context.assets.open("$ASSET_DIR/merges.txt").use { merges ->
        QwenTokenizer(vocab, merges)
      }
    }
  } catch (e: Exception) {
    Log.w(TAG, "Tokenizer tables missing from assets", e)
    null
  }

  /** Output sizes (square, px) the pipeline meta describes graphs for, e.g. `[256, 512]`. */
  fun declaredSizes(meta: JSONObject): List<Int> = BonsaiPipeline.sizes(meta)

  /**
   * The `.tflite` files [size] needs on top of the shared text encoder, in the order
   * text encoder, DiT, VAE decoder.
   */
  fun graphsForSize(meta: JSONObject, size: Int): List<String> {
    val (dit, vae) = BonsaiPipeline.graphFiles(meta, size)
    return listOf(meta.getJSONObject("files").getString("textenc"), dit, vae)
  }
}
