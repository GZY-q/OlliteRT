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

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.hilt.lifecycle.viewmodel.compose.hiltViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.ollitert.llm.server.R
import com.ollitert.llm.server.common.ServerStatus
import com.ollitert.llm.server.ui.common.MarkdownText
import com.ollitert.llm.server.ui.common.SCREEN_CONTENT_MAX_WIDTH
import com.ollitert.llm.server.ui.common.ServerNotRunningBanner
import com.ollitert.llm.server.ui.theme.OlliteRTPrimary

@Composable
fun ChatScreen(
  modifier: Modifier = Modifier,
  viewModel: ChatViewModel = hiltViewModel(),
) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()
  val serverStatus by viewModel.serverStatus.collectAsStateWithLifecycle()
  val modelName by viewModel.activeModelName.collectAsStateWithLifecycle()
  val isServerReady = serverStatus == ServerStatus.RUNNING

  Column(
    modifier = modifier
      .fillMaxSize()
      .imePadding(),
  ) {
    if (!isServerReady) {
      ServerNotRunningBanner(serverStatus = serverStatus)
    }

    ChatPane(
      uiState = uiState,
      modelName = modelName,
      isServerReady = isServerReady,
      onSend = viewModel::sendMessage,
      onStop = viewModel::stopGenerating,
      onClear = viewModel::clearChat,
      modifier = Modifier.weight(1f),
    )
  }
}

@Composable
private fun ChatPane(
  uiState: ChatUiState,
  modelName: String?,
  isServerReady: Boolean,
  onSend: (String) -> Unit,
  onStop: () -> Unit,
  onClear: () -> Unit,
  modifier: Modifier = Modifier,
) {
  var input by rememberSaveable { mutableStateOf("") }
  val listState = rememberLazyListState()

  // Follow the newest content: token deltas grow the last item, so key on its length too.
  val lastMessage = uiState.messages.lastOrNull()
  LaunchedEffect(uiState.messages.size, lastMessage?.content?.length, lastMessage?.thinking?.length) {
    if (uiState.messages.isNotEmpty()) {
      listState.animateScrollToItem(uiState.messages.lastIndex)
    }
  }

  Column(modifier = modifier.fillMaxWidth()) {
    Row(
      modifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 16.dp, vertical = 8.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Text(
        text = modelName?.takeIf { it.isNotBlank() }
          ?: stringResource(R.string.chat_no_model),
        style = MaterialTheme.typography.labelLarge,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.weight(1f),
      )
      if (uiState.messages.isNotEmpty()) {
        IconButton(onClick = onClear) {
          Icon(
            imageVector = Icons.Outlined.DeleteSweep,
            contentDescription = stringResource(R.string.chat_clear),
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }
    }

    if (uiState.messages.isEmpty()) {
      Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
        Text(
          text = stringResource(R.string.chat_empty_hint),
          style = MaterialTheme.typography.bodyMedium,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          textAlign = TextAlign.Center,
          modifier = Modifier.padding(horizontal = 32.dp),
        )
      }
    } else {
      LazyColumn(
        state = listState,
        modifier = Modifier.weight(1f).fillMaxWidth(),
        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        items(uiState.messages, key = { it.id }) { message ->
          MessageBubble(message = message)
        }
      }
    }

    Row(
      modifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 12.dp, vertical = 8.dp),
      verticalAlignment = Alignment.Bottom,
    ) {
      OutlinedTextField(
        value = input,
        onValueChange = { input = it },
        modifier = Modifier.weight(1f),
        placeholder = { Text(stringResource(R.string.chat_input_placeholder)) },
        maxLines = 5,
        shape = RoundedCornerShape(24.dp),
        enabled = isServerReady && !uiState.isGenerating,
      )
      Spacer(modifier = Modifier.width(8.dp))
      if (uiState.isGenerating) {
        IconButton(onClick = onStop) {
          Icon(
            imageVector = Icons.Outlined.Stop,
            contentDescription = stringResource(R.string.chat_stop),
            tint = MaterialTheme.colorScheme.error,
          )
        }
      } else {
        IconButton(
          onClick = {
            onSend(input)
            input = ""
          },
          enabled = isServerReady && input.isNotBlank(),
        ) {
          Icon(
            imageVector = Icons.AutoMirrored.Outlined.Send,
            contentDescription = stringResource(R.string.chat_send),
            tint = if (isServerReady && input.isNotBlank()) {
              OlliteRTPrimary
            } else {
              MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.4f)
            },
          )
        }
      }
    }
  }
}

@Composable
private fun MessageBubble(message: ChatMessage) {
  val isUser = message.role == ChatRole.USER
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start,
  ) {
    Column(
      modifier = Modifier
        .widthIn(max = SCREEN_CONTENT_MAX_WIDTH)
        .clip(
          RoundedCornerShape(
            topStart = 20.dp,
            topEnd = 20.dp,
            bottomStart = if (isUser) 20.dp else 4.dp,
            bottomEnd = if (isUser) 4.dp else 20.dp,
          )
        )
        .background(
          if (isUser) MaterialTheme.colorScheme.primaryContainer
          else MaterialTheme.colorScheme.surfaceContainerHigh
        )
        .padding(horizontal = 14.dp, vertical = 10.dp),
    ) {
      if (message.thinking.isNotBlank()) {
        Text(
          text = stringResource(R.string.chat_thinking),
          style = MaterialTheme.typography.labelSmall,
          fontWeight = FontWeight.SemiBold,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
          text = message.thinking,
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          modifier = Modifier.padding(top = 2.dp, bottom = 6.dp),
        )
      }

      if (message.content.isNotBlank()) {
        if (isUser) {
          Text(
            text = message.content,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onPrimaryContainer,
          )
        } else {
          MarkdownText(
            text = message.content,
            textColor = MaterialTheme.colorScheme.onSurface,
          )
        }
      } else if (message.isStreaming && message.thinking.isBlank()) {
        CircularProgressIndicator(
          modifier = Modifier.size(16.dp),
          strokeWidth = 2.dp,
          color = OlliteRTPrimary,
        )
      }

      message.error?.let { error ->
        Text(
          text = error,
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.error,
          modifier = Modifier.padding(top = 4.dp),
        )
      }
    }
  }
}
