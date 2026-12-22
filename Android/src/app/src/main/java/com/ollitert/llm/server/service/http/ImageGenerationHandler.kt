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

package com.ollitert.llm.server.service.http

import android.content.Context
import android.util.Log
import com.ollitert.llm.server.data.model.EventCategory
import com.ollitert.llm.server.data.repository.RequestLogStore
import com.ollitert.llm.server.imagegen.BonsaiModels
import com.ollitert.llm.server.imagegen.BonsaiPipeline
import com.ollitert.llm.server.imagegen.PngEncoder
import com.ollitert.llm.server.imagegen.PromptRules
import com.ollitert.llm.server.imagegen.QwenImageModels
import com.ollitert.llm.server.imagegen.QwenImagePipeline
import com.ollitert.llm.server.service.inference.ModelLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.addJsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import java.security.SecureRandom
import java.util.Base64

private const val TAG = "OlliteRT.ImageGen"

/**
 * OpenAI-compatible `POST /v1/images/generations` with two interchangeable on-device
 * backends:
 *
 *  - **Bonsai Image 4B** — three fixed-shape LiteRT `.tflite` graphs (Qwen3 tokenizer,
 *    DiT Euler loop, VAE decoder) on CPU/XNNPACK; 256×256 or 512×512, 1–8 steps.
 *  - **Qwen-Image-2.1-Omni** — GGUF denoiser + Qwen3-VL-8B GGUF text encoder +
 *    Qwen-Image-2.1 VAE through the stable-diffusion.cpp JNI backend; up to 1024×1024,
 *    1–50 steps, optional negative prompt / CFG scale. Much heavier than Bonsai: expect
 *    minutes per image even on a flagship phone.
 *
 * Backend selection: a `model` hint containing `qwen` or `bonsai` picks one explicitly;
 * otherwise Bonsai is preferred when its graphs are present, falling back to
 * Qwen-Image when only its components are installed.
 *
 * PoC limits shared by both backends:
 *  - `n` must be 1 — one image per request, generated serially;
 *  - only `response_format: "b64_json"` (the OpenAI default) is produced;
 *  - the LLM engine is temporarily released for the duration of the generation (see
 *    [ModelLifecycle.runWithModelReleasedForExclusiveWork]) and reloaded afterwards, so
 *    image generation and chat never hold native memory at the same time.
 */
internal class ImageGenerationHandler(
  private val context: Context,
  private val modelLifecycle: ModelLifecycle,
) {

  private enum class Backend { BONSAI, QWEN_IMAGE }

  private val meta by lazy { BonsaiModels.loadMeta(context) }
  private val tokenizer by lazy { BonsaiModels.loadTokenizer(context) }
  private val random = SecureRandom()

  /** Signals a client-fixable problem with the request body; turned into HTTP 400. */
  private class BadRequest(message: String) : Exception(message)

  private class Request(
    val prompt: String,
    val negativePrompt: String?,
    val size: Int?,
    val steps: Int?,
    val cfgScale: Float?,
    val seed: Long,
    val model: String?,
  )

  suspend fun handle(body: String, logId: String): HttpResponse {
    val request = try {
      parseRequest(body)
    } catch (e: BadRequest) {
      return httpBadRequest(e.message ?: "Invalid request")
    }

    val backend = when {
      request.model?.contains("qwen", ignoreCase = true) == true -> Backend.QWEN_IMAGE
      request.model?.contains("bonsai", ignoreCase = true) == true -> Backend.BONSAI
      bonsaiGraphsReady() -> Backend.BONSAI
      qwenFilesPresent() -> Backend.QWEN_IMAGE
      else -> Backend.BONSAI // no image files at all: keep the original Bonsai 503 guidance
    }

    return when (backend) {
      Backend.BONSAI -> handleBonsai(request, logId)
      Backend.QWEN_IMAGE -> handleQwenImage(request, logId)
    }
  }

  // ── Bonsai Image 4B (LiteRT .tflite) ─────────────────────────────────────

  /** True when any Qwen-Image component file is present in its model directory. */
  private fun qwenFilesPresent(): Boolean {
    val c = QwenImageModels.discover(QwenImageModels.modelDir(context))
    return c.diffusionModel != null || c.textEncoder != null || c.vae != null || c.visionProjector != null
  }

  private fun bonsaiGraphsReady(): Boolean {
    val pipelineMeta = meta ?: return false
    if (tokenizer == null) return false
    return BonsaiPipeline.readySizes(BonsaiModels.modelDir(context), pipelineMeta).isNotEmpty()
  }

  private suspend fun handleBonsai(request: Request, logId: String): HttpResponse {
    val pipelineMeta = meta ?: return httpServiceUnavailable(
      "Image generation assets are missing from this build " +
        "(assets/${BonsaiModels.ASSET_DIR}/pipeline_meta.json). Rebuild the app so syncImageGenAssets runs."
    )
    val tokenizer = tokenizer ?: return httpServiceUnavailable(
      "Image tokenizer tables are missing from this build " +
        "(assets/${BonsaiModels.ASSET_DIR}/vocab.json, merges.txt). Rebuild the app so syncImageGenAssets runs."
    )

    val refusal = PromptRules.refusal(request.prompt, tokenizer)
    if (refusal != null) {
      return if (request.prompt.isBlank()) httpBadRequest("prompt must be a non-empty string")
      else httpBadRequest(refusal)
    }

    val steps = request.steps ?: BonsaiModels.DEFAULT_STEPS
    if (steps !in BonsaiModels.MIN_STEPS..BonsaiModels.MAX_STEPS) {
      return httpBadRequest("steps must be between ${BonsaiModels.MIN_STEPS} and ${BonsaiModels.MAX_STEPS} for Bonsai")
    }
    if (request.cfgScale != null) {
      return httpBadRequest("cfg_scale is not supported by the Bonsai backend (it is step-distilled) — omit it or select Qwen-Image")
    }

    val modelDir = BonsaiModels.modelDir(context)
    val declaredSizes = BonsaiModels.declaredSizes(pipelineMeta)
    val readySizes = BonsaiPipeline.readySizes(modelDir, pipelineMeta)
    val size = request.size ?: if (256 in readySizes) 256 else readySizes.minOrNull()

    if (request.size != null && request.size !in declaredSizes) {
      return httpBadRequest(
        "size ${request.size}x${request.size} is not supported by this pipeline — " +
          "supported: ${declaredSizes.joinToString { "${it}x$it" }}"
      )
    }
    if (size == null || readySizes.isEmpty()) {
      val missing = BonsaiPipeline.missingFiles(modelDir, pipelineMeta)
      return httpServiceUnavailable(
        "Bonsai image model files are missing. Push the .tflite graphs into ${modelDir.absolutePath} — " +
          "missing: ${missing.joinToString()}"
      )
    }
    if (size !in readySizes) {
      val missing = BonsaiModels.graphsForSize(pipelineMeta, size)
        .filter { BonsaiPipeline.resolveModel(it, modelDir) == null }
      return httpServiceUnavailable(
        "Graphs for ${size}x${size} are missing in ${modelDir.absolutePath} — " +
          "missing: ${missing.joinToString()}. Ready sizes: ${readySizes.joinToString { "${it}x$it" }}"
      )
    }

    val pipeline = BonsaiPipeline(modelDir, pipelineMeta)
    val startedMs = android.os.SystemClock.elapsedRealtime()
    val result = try {
      // Pipeline stages are blocking native calls (seconds each); keep them off the call's
      // dispatcher so other HTTP requests (including the 503 "image generation in progress"
      // answers) stay responsive while a run is in flight.
      withContext(Dispatchers.IO) {
        modelLifecycle.runWithModelReleasedForExclusiveWork {
          pipeline.generate(
            tokenizer = tokenizer,
            prompt = request.prompt,
            seed = request.seed,
            steps = steps,
            size = size,
            status = { status -> Log.d(TAG, "[$logId] $status") },
            progress = { event ->
              if (event is BonsaiPipeline.Progress.StepDone) {
                Log.i(TAG, "[$logId] step ${event.k}/${event.n} ${"%.1f".format(event.ms / 1000)}s")
              }
            },
          )
        }
      }
    } catch (e: ModelLifecycle.ExclusiveWorkBusyException) {
      return httpServiceUnavailable(e.message ?: "Server is busy; retry when the current request finishes.")
    } catch (e: BonsaiPipeline.MissingModels) {
      return httpServiceUnavailable(
        "Bonsai image model files are missing in ${modelDir.absolutePath}: ${e.files.joinToString()}"
      )
    } catch (e: OutOfMemoryError) {
      System.gc()
      Log.e(TAG, "[$logId] OOM while generating ${size}x$size", e)
      RequestLogStore.addEvent(
        "Image generation ran out of memory (${size}x$size)",
        level = com.ollitert.llm.server.data.model.LogLevel.ERROR,
        modelName = BonsaiModels.DISPLAY_NAME,
        category = EventCategory.MODEL,
      )
      return httpInternalError(
        "Out of memory while generating the image — the device does not have enough RAM for the diffusion graphs",
      )
    } catch (e: Exception) {
      Log.e(TAG, "[$logId] Image generation failed (${size}x$size)", e)
      return httpInternalError("image_generation_failed", e.message)
    }

    val png = PngEncoder.encodeRgb(result.rgb, size, size)
    val b64 = Base64.getEncoder().encodeToString(png)
    val created = System.currentTimeMillis() / 1000
    val payload = buildJsonObject {
      put("created", created)
      putJsonArray("data") { addJsonObject { put("b64_json", b64) } }
    }.toString()
    val elapsedS = (android.os.SystemClock.elapsedRealtime() - startedMs) / 1000.0
    Log.i(
      TAG,
      "[$logId] generated ${size}x$size in ${"%.1f".format(elapsedS)}s " +
        "(backend=bonsai, steps=$steps, seed=${request.seed}, png=${png.size}B, ${result.files.joinToString()})",
    )
    RequestLogStore.addEvent(
      "Image generated: ${size}x$size, ${steps} steps, seed ${request.seed}, " +
        "${"%.1f".format(elapsedS)}s (${result.files.joinToString()})",
      modelName = BonsaiModels.DISPLAY_NAME,
      category = EventCategory.MODEL,
    )
    return httpOkJson(payload)
  }

  // ── Qwen-Image-2.1-Omni (stable-diffusion.cpp GGUF backend) ──────────────

  private suspend fun handleQwenImage(request: Request, logId: String): HttpResponse {
    val modelDir = QwenImageModels.modelDir(context)
    val components = QwenImageModels.discover(modelDir)
    val missing = QwenImageModels.missing(components)
    if (missing.isNotEmpty()) {
      return httpServiceUnavailable(
        "Qwen-Image-2.1-Omni model files are missing in ${modelDir.absolutePath} — " +
          "missing: ${missing.joinToString()}. Push the diffusion GGUF, the Qwen3-VL-8B text " +
          "encoder GGUF and the Qwen-Image-2.1 VAE safetensors there (flat or ComfyUI-style sub-folders)."
      )
    }
    if (!QwenImagePipeline.nativeAvailable) {
      return httpServiceUnavailable(
        "Qwen-Image-2.1-Omni files are present, but this APK was built without the native " +
          "stable-diffusion.cpp backend (libqwen_image.so). Rebuild the app to include it."
      )
    }

    val size = request.size ?: QwenImageModels.DEFAULT_SIZE
    if (!QwenImageModels.isSupportedSize(size)) {
      return httpBadRequest(
        "size ${size}x$size is not supported by Qwen-Image — supported: square sizes from " +
          "${QwenImageModels.MIN_SIZE} to ${QwenImageModels.MAX_SIZE} in multiples of " +
          "${QwenImageModels.SIZE_MULTIPLE} (suggested: ${QwenImageModels.SUGGESTED_SIZES.joinToString { "${it}x$it" }})"
      )
    }
    val steps = request.steps ?: QwenImageModels.DEFAULT_STEPS
    if (steps !in QwenImageModels.MIN_STEPS..QwenImageModels.MAX_STEPS) {
      return httpBadRequest("steps must be between ${QwenImageModels.MIN_STEPS} and ${QwenImageModels.MAX_STEPS} for Qwen-Image")
    }
    val cfgScale = request.cfgScale ?: QwenImageModels.DEFAULT_CFG_SCALE
    if (cfgScale < QwenImageModels.MIN_CFG_SCALE || cfgScale > QwenImageModels.MAX_CFG_SCALE) {
      return httpBadRequest("cfg_scale must be between ${QwenImageModels.MIN_CFG_SCALE} and ${QwenImageModels.MAX_CFG_SCALE}")
    }
    val negativePrompt = request.negativePrompt ?: QwenImageModels.DEFAULT_NEGATIVE_PROMPT

    val pipeline = QwenImagePipeline(components)
    val startedMs = android.os.SystemClock.elapsedRealtime()
    val result = try {
      withContext(Dispatchers.IO) {
        modelLifecycle.runWithModelReleasedForExclusiveWork {
          pipeline.generate(
            prompt = request.prompt,
            negativePrompt = negativePrompt,
            width = size,
            height = size,
            steps = steps,
            cfgScale = cfgScale,
            seed = request.seed,
            status = { status -> Log.d(TAG, "[$logId] $status") },
            progress = { event ->
              if (event is QwenImagePipeline.Progress.Stage && event.stage == "sampling") {
                Log.i(TAG, "[$logId] step ${event.completed}/${if (event.total > 0) event.total else "?"}")
              }
            },
          )
        }
      }
    } catch (e: ModelLifecycle.ExclusiveWorkBusyException) {
      return httpServiceUnavailable(e.message ?: "Server is busy; retry when the current request finishes.")
    } catch (e: QwenImagePipeline.MissingModels) {
      return httpServiceUnavailable(
        "Qwen-Image model files are missing in ${modelDir.absolutePath}: ${e.files.joinToString()}"
      )
    } catch (e: QwenImagePipeline.GenerationFailed) {
      Log.e(TAG, "[$logId] Qwen-Image generation failed (${size}x$size)", e)
      return httpInternalError("image_generation_failed", e.message)
    } catch (e: OutOfMemoryError) {
      System.gc()
      Log.e(TAG, "[$logId] OOM while generating ${size}x$size with Qwen-Image", e)
      RequestLogStore.addEvent(
        "Image generation ran out of memory (${size}x$size, Qwen-Image)",
        level = com.ollitert.llm.server.data.model.LogLevel.ERROR,
        modelName = QwenImageModels.DISPLAY_NAME,
        category = EventCategory.MODEL,
      )
      return httpInternalError(
        "Out of memory while generating the image — Qwen-Image-2.1 needs roughly 5-6 GB of free RAM " +
          "for the diffusion model; close other apps or use a smaller size",
      )
    } catch (e: Exception) {
      Log.e(TAG, "[$logId] Qwen-Image generation failed (${size}x$size)", e)
      return httpInternalError("image_generation_failed", e.message)
    }

    val png = PngEncoder.encodeRgb(result.rgb, size, size)
    val b64 = Base64.getEncoder().encodeToString(png)
    val created = System.currentTimeMillis() / 1000
    val payload = buildJsonObject {
      put("created", created)
      putJsonArray("data") { addJsonObject { put("b64_json", b64) } }
    }.toString()
    val elapsedS = (android.os.SystemClock.elapsedRealtime() - startedMs) / 1000.0
    Log.i(
      TAG,
      "[$logId] generated ${size}x$size in ${"%.1f".format(elapsedS)}s " +
        "(backend=qwen-image, steps=$steps, cfg=$cfgScale, seed=${request.seed}, png=${png.size}B, " +
        "${result.files.joinToString()})",
    )
    RequestLogStore.addEvent(
      "Image generated: ${size}x$size, ${steps} steps, cfg $cfgScale, seed ${request.seed}, " +
        "${"%.1f".format(elapsedS)}s (${result.files.joinToString()})",
      modelName = QwenImageModels.DISPLAY_NAME,
      category = EventCategory.MODEL,
    )
    return httpOkJson(payload)
  }

  // ── Request parsing ───────────────────────────────────────────────────────

  private fun parseRequest(body: String): Request {
    val obj = try {
      Json.parseToJsonElement(body) as? JsonObject ?: throw BadRequest("Request body must be a JSON object")
    } catch (e: BadRequest) {
      throw e
    } catch (e: Exception) {
      throw BadRequest("Request body must be valid JSON: ${e.message ?: "parse error"}")
    }

    val prompt = (obj["prompt"] as? JsonPrimitive)
      ?.takeIf { it.isString }
      ?.content
      ?: throw BadRequest("prompt is required and must be a string")
    if (prompt.isBlank()) throw BadRequest("prompt must be a non-empty string")

    val negativePrompt = obj["negative_prompt"]?.let { el ->
      (el as? JsonPrimitive)?.takeIf { it.isString }?.content
        ?: throw BadRequest("negative_prompt must be a string")
    }

    val n = obj["n"]?.let { el ->
      (el as? JsonPrimitive)?.intOrNull ?: throw BadRequest("n must be an integer")
    } ?: 1
    if (n != 1) throw BadRequest("n must be 1: this build generates one image per request")

    val responseFormat = obj["response_format"]?.let { el ->
      (el as? JsonPrimitive)?.takeIf { it.isString }?.content ?: throw BadRequest("response_format must be a string")
    }
    if (responseFormat != null && responseFormat != "b64_json") {
      throw BadRequest("response_format '$responseFormat' is not supported — this server returns b64_json only")
    }

    val size = obj["size"]?.let { el ->
      val raw = (el as? JsonPrimitive)?.takeIf { it.isString }?.content
        ?: throw BadRequest("size must be a string like \"512x512\"")
      val m = Regex("^\\s*(\\d+)\\s*[xX×]\\s*(\\d+)\\s*$").matchEntire(raw)
        ?: throw BadRequest("size must look like \"512x512\"")
      val w = m.groupValues[1].toIntOrNull() ?: throw BadRequest("size must look like \"512x512\"")
      val h = m.groupValues[2].toIntOrNull() ?: throw BadRequest("size must look like \"512x512\"")
      if (w != h) throw BadRequest("Only square sizes are supported (got ${w}x$h)")
      w
    }

    val steps = obj["steps"]?.let { el ->
      (el as? JsonPrimitive)?.intOrNull ?: throw BadRequest("steps must be an integer")
    }

    val cfgScale = obj["cfg_scale"]?.let { el ->
      val v = (el as? JsonPrimitive)?.takeIf { !it.isString }?.doubleOrNull
        ?: throw BadRequest("cfg_scale must be a number")
      v.toFloat()
    }

    val seed = obj["seed"]?.let { el ->
      (el as? JsonPrimitive)?.longOrNull ?: throw BadRequest("seed must be an integer")
    } ?: random.nextLong()

    val model = obj["model"]?.let { el ->
      (el as? JsonPrimitive)?.takeIf { it.isString }?.content
        ?: throw BadRequest("model must be a string")
    }

    return Request(
      prompt = prompt.trim(),
      negativePrompt = negativePrompt,
      size = size,
      steps = steps,
      cfgScale = cfgScale,
      seed = seed,
      model = model,
    )
  }
}
