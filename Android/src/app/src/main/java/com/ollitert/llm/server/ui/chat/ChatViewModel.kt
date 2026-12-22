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
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.ollitert.llm.server.common.ServerStatus
import com.ollitert.llm.server.data.repository.DefaultServerStateRepository
import com.ollitert.llm.server.data.repository.ServerStateRepository
import dagger.hilt.android.lifecycle.HiltViewModel
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import javax.inject.Inject

/** Role of a message in the in-app conversation. */
enum class ChatRole { USER, ASSISTANT }

/** One rendered message. [thinking] holds the model's reasoning when it emits any. */
data class ChatMessage(
  val id: Long,
  val role: ChatRole,
  val content: String,
  val thinking: String = "",
  val isStreaming: Boolean = false,
  val error: String? = null,
)

data class ChatUiState(
  val messages: List<ChatMessage> = emptyList(),
  val isGenerating: Boolean = false,
)

/**
 * Drives the in-app chat screen.
 *
 * Chat calls the already-running local server over loopback, so it only works while
 * the server is up — [serverStatus] lets the UI explain that instead of failing.
 */
@HiltViewModel
class ChatViewModel @Inject constructor(
  @param:ApplicationContext private val context: Context,
  private val serverStateRepository: ServerStateRepository = DefaultServerStateRepository(),
) : ViewModel() {

  private val client = LocalLlmClient(context)

  private val _uiState = MutableStateFlow(ChatUiState())
  val uiState: StateFlow<ChatUiState> = _uiState.asStateFlow()

  val serverStatus: StateFlow<ServerStatus> = serverStateRepository.status
  val activeModelName: StateFlow<String?> = serverStateRepository.activeModelName

  private var nextId = 0L
  private var chatJob: Job? = null

  private fun newId(): Long = ++nextId

  /** True when the server can accept inference requests. */
  fun isServerReady(): Boolean = serverStatus.value == ServerStatus.RUNNING

  fun sendMessage(text: String) {
    val trimmed = text.trim()
    if (trimmed.isEmpty() || _uiState.value.isGenerating) return

    val userMessage = ChatMessage(id = newId(), role = ChatRole.USER, content = trimmed)
    val assistantId = newId()
    _uiState.update {
      it.copy(
        messages = it.messages +
          userMessage +
          ChatMessage(id = assistantId, role = ChatRole.ASSISTANT, content = "", isStreaming = true),
        isGenerating = true,
      )
    }

    // History excludes the placeholder assistant turn that is still being streamed.
    val turns = _uiState.value.messages
      .filter { it.id != assistantId && it.error == null && it.content.isNotBlank() }
      .map { ChatTurn(if (it.role == ChatRole.USER) "user" else "assistant", it.content) }

    chatJob = viewModelScope.launch {
      try {
        client.streamChat(turns) { delta -> appendDelta(assistantId, delta) }
        finishStreaming(assistantId)
      } catch (e: LocalLlmException) {
        failMessage(assistantId, e.message ?: "Chat failed.")
      } catch (e: Exception) {
        failMessage(assistantId, e.message ?: "Chat failed.")
      }
    }
  }

  /** Cancels the in-flight completion; partial output already streamed is kept. */
  fun stopGenerating() {
    chatJob?.cancel()
    chatJob = null
    _uiState.update { state ->
      state.copy(
        isGenerating = false,
        messages = state.messages.map { if (it.isStreaming) it.copy(isStreaming = false) else it },
      )
    }
  }

  fun clearChat() {
    chatJob?.cancel()
    chatJob = null
    _uiState.update { it.copy(messages = emptyList(), isGenerating = false) }
  }

  private fun appendDelta(messageId: Long, delta: String) {
    _uiState.update { state ->
      state.copy(
        messages = state.messages.map { message ->
          if (message.id != messageId) return@map message
          val combined = message.content + delta
          val (thinking, visible) = splitThinking(combined)
          message.copy(content = visible, thinking = thinking)
        }
      )
    }
  }

  private fun finishStreaming(messageId: Long) {
    chatJob = null
    _uiState.update { state ->
      state.copy(
        isGenerating = false,
        messages = state.messages.map {
          if (it.id == messageId) it.copy(isStreaming = false) else it
        },
      )
    }
  }

  private fun failMessage(messageId: Long, error: String) {
    chatJob = null
    _uiState.update { state ->
      state.copy(
        isGenerating = false,
        messages = state.messages.map {
          if (it.id == messageId) it.copy(isStreaming = false, error = error) else it
        },
      )
    }
  }

  /**
   * Splits streamed text into its reasoning and visible parts.
   *
   * The server streams thinking inline as `<think>…</think>`, so an unterminated tag
   * means reasoning is still arriving and nothing is visible yet.
   */
  private fun splitThinking(raw: String): Pair<String, String> {
    val openIndex = raw.indexOf(THINK_OPEN)
    if (openIndex < 0) return "" to raw
    val afterOpen = openIndex + THINK_OPEN.length
    val closeIndex = raw.indexOf(THINK_CLOSE, afterOpen)
    return if (closeIndex < 0) {
      raw.substring(afterOpen) to raw.substring(0, openIndex)
    } else {
      val thinking = raw.substring(afterOpen, closeIndex)
      val visible = raw.substring(0, openIndex) + raw.substring(closeIndex + THINK_CLOSE.length)
      thinking to visible
    }
  }

  private companion object {
    const val THINK_OPEN = "<think>"
    const val THINK_CLOSE = "</think>"
  }
}
