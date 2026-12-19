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

package com.ollitert.llm.server.service.routes

import com.ollitert.llm.server.service.http.KtorServer
import com.ollitert.llm.server.service.http.withRequestLogging
import io.ktor.server.application.call
import io.ktor.server.routing.Routing
import io.ktor.server.routing.post

/**
 * Image-generation route definitions.
 *
 * `POST /v1/images/generations` is OpenAI-compatible (prompt / size / n / response_format)
 * and runs the on-device Bonsai diffusion pipeline; see [ImageGenerationHandler] for the
 * PoC limits. Image edits/variations stay unsupported and are answered by
 * [com.ollitert.llm.server.service.http.RouteResolver].
 */
internal fun Routing.imageRoutes(server: KtorServer) {
  with(server) {
    post("/v1/images/generations") {
      if (!requireInferenceRequest(call)) return@post
      withRequestLogging(call, inferenceRequest = true) { body, captureBody, _, logId, _, _ ->
        captureBody(body)
        imageGenerationHandler.handle(body, logId)
      }
    }
  }
}
