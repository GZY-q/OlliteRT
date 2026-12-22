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

package com.ollitert.llm.server.ui.chat

import android.content.Context
import android.util.Log
import com.ollitert.llm.server.common.ServerMetrics
import com.ollitert.llm.server.data.prefs.BindAddressResult
import com.ollitert.llm.server.data.prefs.ServerPrefs
import com.ollitert.llm.server.data.prefs.formatHostForUrl
import com.ollitert.llm.server.data.prefs.resolveHost
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.job
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.net.Proxy
import java.util.Base64
import java.util.concurrent.TimeUnit

private const val TAG = "OlliteRT.LocalClient"

/** Streaming reads must outlive the slowest token gap, so no read timeout is applied. */
private const val CHAT_READ_TIMEOUT_SECONDS = 15L * 60L

/**
 * On-device image generation can take minutes (Qwen-Image on a phone), and the request
 * blocks for the whole run because the response is a single JSON document.
 */
private const val IMAGE_READ_TIMEOUT_SECONDS = 90L * 60L

private const val CONNECT_TIMEOUT_SECONDS = 10L

/** One turn of conversation history sent to `/v1/chat/completions`. */
data class ChatTurn(val role: String, val content: String)

/** Failure surfaced to the UI with a message that is already user-presentable. */
class LocalLlmException(message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * Talks to the app's own HTTP server over loopback so the in-app chat and image
 * generation reuse the exact same pipeline as any external OpenAI client:
 * model selection, prompt compaction, streaming, thinking, request logs, metrics,
 * and the on-device diffusion backends.
 *
 * Nothing here touches the inference layer directly — the server must be running.
 */
class LocalLlmClient(private val context: Context) {

  private val json = Json { ignoreUnknownKeys = true }

  private val jsonMediaType = "application/json".toMediaType()

  // The server is on loopback / the LAN bind address: never route these calls through
  // a Wi-Fi HTTP proxy (a proxy rejects 127.0.0.1 with 502 Bad Gateway).
  private val chatHttpClient: OkHttpClient = OkHttpClient.Builder()
    .proxy(Proxy.NO_PROXY)
    .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
    .readTimeout(CHAT_READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
    .build()

  private val imageHttpClient: OkHttpClient = OkHttpClient.Builder()
    .proxy(Proxy.NO_PROXY)
    .connectTimeout(CONNECT_TIMEOUT_SECONDS, TimeUnit.SECONDS)
    .readTimeout(IMAGE_READ_TIMEOUT_SECONDS, TimeUnit.SECONDS)
    .build()

  /**
   * Loopback base URL of the running server, or null when no port is resolvable.
   *
   * A wildcard bind still answers on loopback; a custom bind only answers on its own
   * address, so the configured host is reused verbatim in that case.
   */
  fun baseUrl(): String? {
    val port = ServerMetrics.port.value.takeIf { it in 1..65535 } ?: ServerPrefs.getPort(context)
    if (port !in 1..65535) return null
    val host = when (val resolved = ServerPrefs.getServerBindConfig(context).resolveHost()) {
      is BindAddressResult.Valid ->
        if (resolved.host == "0.0.0.0" || resolved.host == "::") "127.0.0.1" else resolved.host
      is BindAddressResult.Invalid -> "127.0.0.1"
    }
    return "http://${formatHostForUrl(host)}:$port"
  }

  /**
   * Streams a chat completion, invoking [onDelta] for every content delta.
   *
   * Thinking output arrives inline as `<think>…</think>` inside the content deltas,
   * matching what external OpenAI clients receive.
   *
   * Cancelling the calling coroutine cancels the HTTP call and stops native generation
   * through the server's existing client-disconnect handling.
   */
  suspend fun streamChat(
    turns: List<ChatTurn>,
    onDelta: (String) -> Unit,
  ) = withContext(Dispatchers.IO) {
    val base = baseUrl() ?: throw LocalLlmException("Server port is not configured.")
    val payload = buildJsonObject {
      // `model` is intentionally omitted so the server uses whichever model is loaded.
      put("stream", true)
      put("messages", buildJsonArray {
        turns.forEach { turn ->
          add(buildJsonObject {
            put("role", turn.role)
            put("content", turn.content)
          })
        }
      })
    }.toString()

    val request = newRequest("$base/v1/chat/completions", payload)
    val call = chatHttpClient.newCall(request)
    // Cancelling the coroutine must tear the socket down so the server stops generating.
    currentCoroutineContext().job.invokeOnCompletion { call.cancel() }

    try {
      call.execute().use { response ->
        if (!response.isSuccessful) throw LocalLlmException(describeFailure(response))
        val source = response.body?.source()
          ?: throw LocalLlmException("Server returned an empty response.")
        while (true) {
          val line = source.readUtf8Line() ?: break
          if (!line.startsWith(SSE_DATA_PREFIX)) continue
          val data = line.removePrefix(SSE_DATA_PREFIX).trim()
          if (data.isEmpty()) continue
          if (data == SSE_DONE) break
          val delta = extractDelta(data) ?: continue
          if (delta.isNotEmpty()) onDelta(delta)
        }
      }
    } catch (e: IOException) {
      if (call.isCanceled()) throw LocalLlmException("Generation stopped.", e)
      Log.w(TAG, "Chat request failed", e)
      throw LocalLlmException("Could not reach the local server: ${e.message ?: "connection failed"}", e)
    }
  }

  /**
   * Generates one image on-device and returns the decoded PNG bytes.
   *
   * The server releases the LLM engine for the duration of the run, so chat and image
   * generation never hold native memory at the same time.
   */
  suspend fun generateImage(
    prompt: String,
    size: Int?,
    steps: Int?,
    model: String? = null,
    negativePrompt: String? = null,
    cfgScale: Float? = null,
    seed: Long? = null,
  ): ByteArray = withContext(Dispatchers.IO) {
    val base = baseUrl() ?: throw LocalLlmException("Server port is not configured.")
    val payload = buildJsonObject {
      put("prompt", prompt)
      put("n", 1)
      put("response_format", "b64_json")
      size?.let { put("size", "${it}x$it") }
      steps?.let { put("steps", it) }
      model?.let { put("model", it) }
      negativePrompt?.let { put("negative_prompt", it) }
      cfgScale?.let { put("cfg_scale", it.toDouble()) }
      seed?.let { put("seed", it) }
    }.toString()

    val request = newRequest("$base/v1/images/generations", payload)
    val call = imageHttpClient.newCall(request)
    currentCoroutineContext().job.invokeOnCompletion { call.cancel() }

    try {
      call.execute().use { response ->
        val body = response.body?.string().orEmpty()
        if (!response.isSuccessful) throw LocalLlmException(describeFailure(response, body))
        val encoded = extractB64Image(body)
          ?: throw LocalLlmException("Server response did not contain an image.")
        try {
          Base64.getDecoder().decode(encoded)
        } catch (e: IllegalArgumentException) {
          throw LocalLlmException("Server returned a malformed image payload.", e)
        }
      }
    } catch (e: IOException) {
      if (call.isCanceled()) throw LocalLlmException("Image generation stopped.", e)
      Log.w(TAG, "Image request failed", e)
      throw LocalLlmException("Could not reach the local server: ${e.message ?: "connection failed"}", e)
    }
  }

  private fun newRequest(url: String, jsonBody: String): Request {
    val builder = Request.Builder()
      .url(url)
      .post(jsonBody.toRequestBody(jsonMediaType))
    // The server rejects requests without an explicit Content-Length; OkHttp sets one
    // for a string body, which satisfies that admission check.
    val token = ServerPrefs.getBearerToken(context)
    if (token.isNotBlank()) builder.header("Authorization", "Bearer $token")
    return builder.build()
  }

  /** Reads `choices[0].delta.content` from one SSE chunk; null when the chunk carries no text. */
  private fun extractDelta(data: String): String? = try {
    val chunk = json.parseToJsonElement(data) as? JsonObject ?: return null
    val choice = chunk["choices"]?.jsonArray?.firstOrNull()?.jsonObject ?: return null
    val delta = choice["delta"]?.jsonObject ?: return null
    delta["content"]?.jsonPrimitive?.contentOrNull
  } catch (e: Exception) {
    Log.w(TAG, "Skipping unparsable SSE chunk", e)
    null
  }

  private fun extractB64Image(body: String): String? = try {
    val root = json.parseToJsonElement(body) as? JsonObject ?: return null
    root["data"]?.jsonArray?.firstOrNull()?.jsonObject?.get("b64_json")?.jsonPrimitive?.contentOrNull
  } catch (e: Exception) {
    Log.w(TAG, "Could not parse image response", e)
    null
  }

  /** Turns a non-2xx response into a readable message, preferring the server's own error text. */
  private fun describeFailure(response: Response, preReadBody: String? = null): String {
    val body = preReadBody ?: runCatching { response.body?.string().orEmpty() }.getOrDefault("")
    val serverMessage = extractErrorMessage(body)
    val base = serverMessage ?: "Request failed with HTTP ${response.code}."
    return when (response.code) {
      401 -> "$base (Set the bearer token in Settings, or the in-app chat cannot authenticate.)"
      403 -> "$base (Check the client IP access rules in Settings — loopback may be blocked.)"
      else -> base
    }
  }

  private fun extractErrorMessage(body: String): String? = try {
    val root = json.parseToJsonElement(body) as? JsonObject ?: return null
    root["error"]?.jsonObject?.get("message")?.jsonPrimitive?.contentOrNull
      ?: root["error"]?.jsonPrimitive?.contentOrNull
  } catch (_: Exception) {
    null
  }

  private companion object {
    const val SSE_DATA_PREFIX = "data:"
    const val SSE_DONE = "[DONE]"
  }
}
