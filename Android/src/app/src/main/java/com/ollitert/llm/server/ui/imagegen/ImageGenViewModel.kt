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

package com.ollitert.llm.server.ui.imagegen

import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.ollitert.llm.server.R
import com.ollitert.llm.server.common.ServerStatus
import com.ollitert.llm.server.data.repository.DefaultServerStateRepository
import com.ollitert.llm.server.data.repository.ServerStateRepository
import com.ollitert.llm.server.imagegen.ImageModelStatus
import com.ollitert.llm.server.imagegen.ImageModelStatusReader
import com.ollitert.llm.server.ui.chat.LocalLlmClient
import com.ollitert.llm.server.ui.chat.LocalLlmException
import dagger.hilt.android.lifecycle.HiltViewModel
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import javax.inject.Inject

/** Backend selector shown on the image screen; maps to the API `model` hint. */
enum class ImageBackendChoice(val hint: String?, val labelResId: Int) {
  AUTO(null, R.string.img_backend_auto),
  QWEN_IMAGE("qwen-image", R.string.img_backend_qwen),
  BONSAI("bonsai", R.string.img_backend_bonsai),
}

/** Result of one image generation run. [pngBytes] is null when the run failed. */
data class GeneratedImage(
  val id: Long,
  val prompt: String,
  val size: Int?,
  val pngBytes: ByteArray?,
  val error: String? = null,
  val elapsedSeconds: Double = 0.0,
) {
  // ByteArray uses identity equality, so a data class copy would otherwise break
  // Compose's structural comparison and force needless recomposition.
  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is GeneratedImage) return false
    return id == other.id &&
      prompt == other.prompt &&
      size == other.size &&
      pngBytes?.contentEquals(other.pngBytes ?: byteArrayOf()) != false &&
      error == other.error &&
      elapsedSeconds == other.elapsedSeconds
  }

  override fun hashCode(): Int {
    var result = id.hashCode()
    result = 31 * result + prompt.hashCode()
    result = 31 * result + (size ?: 0)
    result = 31 * result + (pngBytes?.contentHashCode() ?: 0)
    result = 31 * result + (error?.hashCode() ?: 0)
    result = 31 * result + elapsedSeconds.hashCode()
    return result
  }
}

data class ImageGenUiState(
  val status: ImageModelStatus? = null,
  val isScanning: Boolean = false,
  val isGeneratingImage: Boolean = false,
  val images: List<GeneratedImage> = emptyList(),
  val selectedBackend: ImageBackendChoice = ImageBackendChoice.AUTO,
  val selectedSize: Int = 256,
  val steps: Int = 4,
  val cfgScale: Float = 5.0f,
  val imageError: String? = null,
)

/**
 * Drives the in-app image generation screen.
 *
 * Generation calls the app's own HTTP server over loopback (so it shares auth, the
 * exclusive LLM-release lease and request logs with external clients); the screen only
 * works while the server is running, and [serverStatus] lets the UI explain that.
 */
@HiltViewModel
class ImageGenViewModel @Inject constructor(
  @param:ApplicationContext private val context: Context,
  private val serverStateRepository: ServerStateRepository = DefaultServerStateRepository(),
) : ViewModel() {

  private val client = LocalLlmClient(context)

  private val _uiState = MutableStateFlow(ImageGenUiState())
  val uiState: StateFlow<ImageGenUiState> = _uiState.asStateFlow()

  val serverStatus: StateFlow<ServerStatus> = serverStateRepository.status

  private var nextId = 0L
  private var imageJob: Job? = null

  init {
    refreshStatus()
  }

  /** Re-scans the model directories on an IO thread (GGUF headers, Bonsai graphs). */
  fun refreshStatus() {
    if (_uiState.value.isScanning) return
    _uiState.update { it.copy(isScanning = true) }
    viewModelScope.launch {
      val status = withContext(Dispatchers.IO) {
        runCatching { ImageModelStatusReader.read(context) }.getOrNull()
      }
      _uiState.update { state ->
        if (status == null) {
          state.copy(isScanning = false)
        } else {
          state.copy(status = status, isScanning = false).coercedToBackend(status)
        }
      }
    }
  }

  /** Backend the current selection resolves to (mirrors the server's auto rules). */
  fun effectiveBackend(state: ImageGenUiState): ImageBackendChoice {
    if (state.selectedBackend != ImageBackendChoice.AUTO) return state.selectedBackend
    val status = state.status ?: return ImageBackendChoice.QWEN_IMAGE
    return if (status.bonsaiReady) ImageBackendChoice.BONSAI else ImageBackendChoice.QWEN_IMAGE
  }

  fun isBackendReady(choice: ImageBackendChoice, status: ImageModelStatus?): Boolean {
    if (status == null) return false
    return when (choice) {
      ImageBackendChoice.AUTO -> status.anyReady
      ImageBackendChoice.QWEN_IMAGE -> status.qwenReady
      ImageBackendChoice.BONSAI -> status.bonsaiReady
    }
  }

  fun maxStepsFor(choice: ImageBackendChoice): Int =
    if (choice == ImageBackendChoice.BONSAI) 8 else 50

  fun availableSizes(choice: ImageBackendChoice): List<Int> =
    if (choice == ImageBackendChoice.BONSAI) listOf(256, 512) else listOf(256, 512, 768, 1024)

  fun selectBackend(choice: ImageBackendChoice) {
    _uiState.update { state ->
      val changed = state.copy(selectedBackend = choice)
      changed.coercedToBackend(state.status)
    }
  }

  fun setSize(size: Int) {
    _uiState.update { state ->
      if (size in availableSizes(effectiveBackend(state))) state.copy(selectedSize = size) else state
    }
  }

  fun setSteps(steps: Int) {
    _uiState.update { state ->
      val max = maxStepsFor(effectiveBackend(state))
      state.copy(steps = steps.coerceIn(1, max))
    }
  }

  fun setCfgScale(scale: Float) {
    _uiState.update { it.copy(cfgScale = scale.coerceIn(1.0f, 10.0f)) }
  }

  fun generateImage(prompt: String, negativePrompt: String = "", seedText: String = "") {
    val state = _uiState.value
    val trimmed = prompt.trim()
    if (trimmed.isEmpty() || state.isGeneratingImage) return

    val backend = effectiveBackend(state)
    if (!isBackendReady(backend, state.status)) {
      _uiState.update { it.copy(imageError = context.getString(R.string.img_backend_unavailable)) }
      return
    }
    val seed: Long? = seedText.trim().takeIf { it.isNotEmpty() }?.let { raw ->
      raw.toLongOrNull() ?: run {
        _uiState.update { it.copy(imageError = context.getString(R.string.img_seed_invalid)) }
        return
      }
    }
    val qwen = backend == ImageBackendChoice.QWEN_IMAGE
    val modelHint = if (state.selectedBackend == ImageBackendChoice.AUTO) null else state.selectedBackend.hint
    val size = state.selectedSize
    val steps = state.steps.coerceIn(1, maxStepsFor(backend))
    val negative = if (qwen) negativePrompt.trim().takeIf { it.isNotEmpty() } else null
    val cfg = if (qwen) state.cfgScale else null

    _uiState.update { it.copy(isGeneratingImage = true, imageError = null) }
    imageJob = viewModelScope.launch {
      val startedAt = System.nanoTime()
      try {
        val png = client.generateImage(
          prompt = trimmed,
          size = size,
          steps = steps,
          model = modelHint,
          negativePrompt = negative,
          cfgScale = cfg,
          seed = seed,
        )
        val elapsed = (System.nanoTime() - startedAt) / 1_000_000_000.0
        _uiState.update {
          it.copy(
            isGeneratingImage = false,
            images = listOf(
              GeneratedImage(
                id = ++nextId,
                prompt = trimmed,
                size = size,
                pngBytes = png,
                elapsedSeconds = elapsed,
              )
            ) + it.images,
          )
        }
      } catch (e: LocalLlmException) {
        val message = e.message ?: context.getString(R.string.img_generate_failed)
        _uiState.update {
          it.copy(
            isGeneratingImage = false,
            imageError = message,
            images = listOf(
              GeneratedImage(id = ++nextId, prompt = trimmed, size = size, pngBytes = null, error = message)
            ) + it.images,
          )
        }
      } catch (e: Exception) {
        val message = e.message ?: context.getString(R.string.img_generate_failed)
        _uiState.update { it.copy(isGeneratingImage = false, imageError = message) }
      } finally {
        imageJob = null
      }
    }
  }

  fun cancelImageGeneration() {
    imageJob?.cancel()
    imageJob = null
    _uiState.update { it.copy(isGeneratingImage = false) }
  }

  fun clearImages() {
    imageJob?.cancel()
    imageJob = null
    _uiState.update { it.copy(images = emptyList(), isGeneratingImage = false, imageError = null) }
  }

  private fun ImageGenUiState.coercedToBackend(status: ImageModelStatus?): ImageGenUiState {
    val backend = effectiveBackend(this)
    val sizes = availableSizes(backend)
    val maxSteps = maxStepsFor(backend)
    val coercedSize = if (selectedSize in sizes) {
      selectedSize
    } else {
      sizes.lastOrNull { it <= selectedSize } ?: sizes.first()
    }
    return copy(selectedSize = coercedSize, steps = steps.coerceIn(1, maxSteps))
  }
}
