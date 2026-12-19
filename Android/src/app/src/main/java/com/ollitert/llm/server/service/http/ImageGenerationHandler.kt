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
import com.ollitert.llm.server.service.inference.ModelLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.addJsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import java.security.SecureRandom
import java.util.Base64

private const val TAG = "OlliteRT.ImageGen"

/**
 * OpenAI-compatible `POST /v1/images/generations` backed by the on-device Bonsai Image 4B
 * diffusion pipeline (LiteRT `CompiledModel` on CPU/XNNPACK).
 *
 * PoC limits (documented in the route's error messages):
 *  - `n` must be 1 — one image per request, generated serially;
 *  - only `response_format: "b64_json"` (the OpenAI default) is produced;
 *  - the pipeline graphs must have been pushed to [BonsaiModels.modelDir] beforehand;
 *  - the LLM engine is temporarily released for the duration of the generation (see
 *    [ModelLifecycle.runWithModelReleasedForExclusiveWork]) and reloaded afterwards, so
 *    image generation and chat never hold native memory at the same time.
 */
internal class ImageGenerationHandler(
  private val context: Context,
  private val modelLifecycle: ModelLifecycle,
) {

  private val meta by lazy { BonsaiModels.loadMeta(context) }
  private val tokenizer by lazy { BonsaiModels.loadTokenizer(context) }
  private val random = SecureRandom()

  /** Signals a client-fixable problem with the request body; turned into HTTP 400. */
  private class BadRequest(message: String) : Exception(message)

  private class Request(
    val prompt: String,
    val size: Int?,
    val steps: Int,
    val seed: Long,
  )

  suspend fun handle(body: String, logId: String): HttpResponse {
    val request = try {
      parseRequest(body)
    } catch (e: BadRequest) {
      return httpBadRequest(e.message ?: "Invalid request")
    }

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
            steps = request.steps,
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
        "(steps=${request.steps}, seed=${request.seed}, png=${png.size}B, ${result.files.joinToString()})",
    )
    RequestLogStore.addEvent(
      "Image generated: ${size}x$size, ${request.steps} steps, seed ${request.seed}, " +
        "${"%.1f".format(elapsedS)}s (${result.files.joinToString()})",
      modelName = BonsaiModels.DISPLAY_NAME,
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
    } ?: BonsaiModels.DEFAULT_STEPS
    if (steps !in BonsaiModels.MIN_STEPS..BonsaiModels.MAX_STEPS) {
      throw BadRequest("steps must be between ${BonsaiModels.MIN_STEPS} and ${BonsaiModels.MAX_STEPS}")
    }

    val seed = obj["seed"]?.let { el ->
      (el as? JsonPrimitive)?.longOrNull ?: throw BadRequest("seed must be an integer")
    } ?: random.nextLong()

    // "model" is accepted and ignored: only one image pipeline is installed in this build.
    return Request(prompt = prompt.trim(), size = size, steps = steps, seed = seed)
  }
}
