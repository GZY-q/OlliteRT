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

import android.content.ContentValues
import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.widget.Toast
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Remove
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.hilt.lifecycle.viewmodel.compose.hiltViewModel
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.ollitert.llm.server.R
import com.ollitert.llm.server.common.ServerStatus
import com.ollitert.llm.server.imagegen.ImageComponentState
import com.ollitert.llm.server.imagegen.ImageModelStatus
import com.ollitert.llm.server.ui.common.ServerNotRunningBanner
import com.ollitert.llm.server.ui.theme.OlliteRTPrimary
import kotlinx.coroutines.delay
import java.io.IOException
import java.util.Locale

private val CFG_SCALE_OPTIONS = listOf(1.0f, 3.0f, 5.0f, 7.0f)

/**
 * In-app image generation tab: shows whether the Qwen-Image-2.1-Omni / Bonsai backends
 * are installed, lets the user pick backend/size/steps/CFG and generates PNGs straight
 * on the phone through the local server.
 */
@Composable
fun ImageScreen(
  modifier: Modifier = Modifier,
  viewModel: ImageGenViewModel = hiltViewModel(),
) {
  val uiState by viewModel.uiState.collectAsStateWithLifecycle()
  val serverStatus by viewModel.serverStatus.collectAsStateWithLifecycle()
  val isServerReady = serverStatus == ServerStatus.RUNNING
  val context = LocalContext.current

  var prompt by rememberSaveable { mutableStateOf("") }
  var negativePrompt by rememberSaveable { mutableStateOf("") }
  var seedText by rememberSaveable { mutableStateOf("") }
  var showAdvanced by rememberSaveable { mutableStateOf(false) }

  // Model folders can change while the app is open (adb push); re-scan on resume.
  val lifecycleOwner = LocalLifecycleOwner.current
  DisposableEffect(lifecycleOwner) {
    val observer = LifecycleEventObserver { _, event ->
      if (event == Lifecycle.Event.ON_RESUME) viewModel.refreshStatus()
    }
    lifecycleOwner.lifecycle.addObserver(observer)
    onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
  }
  LaunchedEffect(isServerReady) {
    if (isServerReady) viewModel.refreshStatus()
  }

  var elapsedSec by remember { mutableLongStateOf(0L) }
  LaunchedEffect(uiState.isGeneratingImage) {
    if (!uiState.isGeneratingImage) {
      elapsedSec = 0L
      return@LaunchedEffect
    }
    val start = SystemClock.elapsedRealtime()
    while (true) {
      elapsedSec = (SystemClock.elapsedRealtime() - start) / 1000L
      delay(500)
    }
  }

  val effectiveBackend = viewModel.effectiveBackend(uiState)
  val backendReady = viewModel.isBackendReady(effectiveBackend, uiState.status)
  val qwenActive = effectiveBackend == ImageBackendChoice.QWEN_IMAGE
  val maxSteps = viewModel.maxStepsFor(effectiveBackend)
  val sizes = viewModel.availableSizes(effectiveBackend)
  val canGenerate = isServerReady && prompt.isNotBlank() && !uiState.isGeneratingImage && backendReady
  val listState = rememberLazyListState()

  // Scroll to the generating card / newest result so the outcome is not hidden below
  // the controls: item 2 is "generating" while running, otherwise the results header.
  LaunchedEffect(uiState.images.size, uiState.isGeneratingImage) {
    if (uiState.isGeneratingImage || uiState.images.isNotEmpty()) {
      listState.animateScrollToItem(2)
    }
  }

  Column(modifier = modifier.fillMaxSize().imePadding()) {
    if (!isServerReady) {
      ServerNotRunningBanner(serverStatus = serverStatus)
    }

    LazyColumn(
      state = listState,
      modifier = Modifier.weight(1f).fillMaxWidth(),
      contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
      verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
      item(key = "model_status") {
        ImageModelStatusCard(
          status = uiState.status,
          isScanning = uiState.isScanning,
          effectiveBackend = effectiveBackend,
          selectedBackend = uiState.selectedBackend,
          onRefresh = viewModel::refreshStatus,
        )
      }

      item(key = "controls") {
        GenerationControls(
          uiState = uiState,
          sizes = sizes,
          maxSteps = maxSteps,
          qwenActive = qwenActive,
          backendReady = backendReady,
          showAdvanced = showAdvanced,
          negativePrompt = negativePrompt,
          seedText = seedText,
          onBackendSelected = viewModel::selectBackend,
          onSizeSelected = viewModel::setSize,
          onStepsChanged = viewModel::setSteps,
          onCfgSelected = viewModel::setCfgScale,
          onToggleAdvanced = { showAdvanced = !showAdvanced },
          onNegativePromptChange = { negativePrompt = it },
          onSeedChange = { seedText = it },
          isBackendReady = { choice -> viewModel.isBackendReady(choice, uiState.status) },
        )
      }

      if (uiState.isGeneratingImage) {
        item(key = "generating") {
          GeneratingCard(
            elapsedSec = elapsedSec,
            size = uiState.selectedSize,
            steps = uiState.steps,
          )
        }
      }

      if (uiState.images.isEmpty() && !uiState.isGeneratingImage) {
        item(key = "empty") {
          Text(
            text = stringResource(R.string.chat_image_empty_hint),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 28.dp),
          )
        }
      } else if (uiState.images.isNotEmpty()) {
        item(key = "results_header") {
          Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Text(
              text = stringResource(R.string.img_results_title),
              style = MaterialTheme.typography.labelLarge,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
              modifier = Modifier.weight(1f),
            )
            IconButton(onClick = viewModel::clearImages, enabled = !uiState.isGeneratingImage) {
              Icon(
                imageVector = Icons.Outlined.DeleteSweep,
                contentDescription = stringResource(R.string.chat_clear),
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
        items(uiState.images, key = { it.id }) { image ->
          GeneratedImageCard(
            image = image,
            onSave = { bytes -> savePngToGallery(context, bytes) },
          )
        }
      }
    }

    uiState.imageError?.let { error ->
      Text(
        text = error,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.error,
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 2.dp),
      )
    }

    Column(
      modifier = Modifier
        .fillMaxWidth()
        .background(MaterialTheme.colorScheme.surfaceContainerLow)
        .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
      OutlinedTextField(
        value = prompt,
        onValueChange = { prompt = it },
        modifier = Modifier.fillMaxWidth(),
        placeholder = { Text(stringResource(R.string.chat_image_prompt_placeholder)) },
        maxLines = 3,
        shape = RoundedCornerShape(20.dp),
        enabled = isServerReady && !uiState.isGeneratingImage,
      )
      Spacer(modifier = Modifier.height(8.dp))
      if (uiState.isGeneratingImage) {
        OutlinedButton(
          onClick = viewModel::cancelImageGeneration,
          modifier = Modifier.fillMaxWidth(),
        ) {
          Icon(
            imageVector = Icons.Outlined.Stop,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.error,
          )
          Spacer(modifier = Modifier.width(6.dp))
          Text(text = stringResource(R.string.img_cancel), color = MaterialTheme.colorScheme.error)
        }
      } else {
        Button(
          onClick = { viewModel.generateImage(prompt, negativePrompt, seedText) },
          enabled = canGenerate,
          modifier = Modifier.fillMaxWidth(),
        ) {
          Icon(imageVector = Icons.Outlined.AutoAwesome, contentDescription = null)
          Spacer(modifier = Modifier.width(6.dp))
          Text(text = stringResource(R.string.img_generate))
        }
      }
    }
  }
}

@Composable
private fun ImageModelStatusCard(
  status: ImageModelStatus?,
  isScanning: Boolean,
  effectiveBackend: ImageBackendChoice,
  selectedBackend: ImageBackendChoice,
  onRefresh: () -> Unit,
) {
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(RoundedCornerShape(20.dp))
      .background(MaterialTheme.colorScheme.surfaceContainerHigh)
      .padding(12.dp),
  ) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Icon(
        imageVector = Icons.Outlined.Image,
        contentDescription = null,
        tint = OlliteRTPrimary,
        modifier = Modifier.size(20.dp),
      )
      Spacer(modifier = Modifier.width(8.dp))
      Text(
        text = stringResource(R.string.img_status_title),
        style = MaterialTheme.typography.titleSmall,
        color = MaterialTheme.colorScheme.onSurface,
        modifier = Modifier.weight(1f),
      )
      if (isScanning) {
        CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
        Spacer(modifier = Modifier.width(6.dp))
      }
      IconButton(onClick = onRefresh, enabled = !isScanning) {
        Icon(
          imageVector = Icons.Outlined.Refresh,
          contentDescription = stringResource(R.string.img_refresh),
          tint = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    }

    if (status == null) {
      Text(
        text = stringResource(R.string.img_status_scanning),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    } else {
      QwenStatusSection(status)
      Spacer(modifier = Modifier.height(8.dp))
      BonsaiStatusSection(status)
      if (selectedBackend == ImageBackendChoice.AUTO) {
        Text(
          text = stringResource(
            R.string.img_auto_hint,
            stringResource(if (effectiveBackend == ImageBackendChoice.BONSAI) R.string.img_backend_bonsai else R.string.img_backend_qwen),
          ),
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
          modifier = Modifier.padding(top = 8.dp),
        )
      }
    }
  }
}

@Composable
private fun QwenStatusSection(status: ImageModelStatus) {
  val missingLabels = status.qwenMissingComponents.map { componentLabel(it.id) }
  val headline = when {
    status.qwenReady -> stringResource(R.string.img_status_ready)
    !status.qwenNativeAvailable -> stringResource(R.string.img_status_native_missing)
    !status.qwenInstalled -> stringResource(R.string.img_status_not_installed)
    else -> stringResource(R.string.img_status_missing_components, missingLabels.joinToString("、"))
  }
  val ok = status.qwenReady
  BackendStatusBlock(
    title = "Qwen-Image-2.1-Omni",
    headline = headline,
    ok = ok,
    warn = status.qwenInstalled && !status.qwenNativeAvailable,
    icon = when {
      ok -> Icons.Outlined.CheckCircle
      status.qwenInstalled -> Icons.Outlined.ErrorOutline
      else -> Icons.Outlined.ErrorOutline
    },
  ) {
    status.qwenComponents.filter { it.present }.mapNotNull { it.fileName }.takeIf { it.isNotEmpty() }?.let { names ->
      Text(
        text = names.joinToString(" · "),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
    if (!ok) {
      Text(
        text = stringResource(R.string.img_folder, status.qwenDir),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontFamily = FontFamily.Monospace,
      )
    }
  }
}

@Composable
private fun BonsaiStatusSection(status: ImageModelStatus) {
  val headline = when {
    status.bonsaiReady -> stringResource(
      R.string.img_bonsai_ready,
      status.bonsaiReadySizes.joinToString("/") { it.toString() },
    )
    !status.bonsaiAssetsAvailable -> stringResource(R.string.img_status_not_in_build)
    status.bonsaiMissingFiles.isEmpty() -> stringResource(R.string.img_status_not_installed)
    else -> stringResource(R.string.img_status_optional_not_installed)
  }
  BackendStatusBlock(
    title = "Bonsai Image 4B",
    headline = headline,
    ok = status.bonsaiReady,
    warn = false,
    icon = if (status.bonsaiReady) Icons.Outlined.CheckCircle else Icons.Outlined.ErrorOutline,
  ) {
    if (!status.bonsaiReady && status.bonsaiAssetsAvailable && status.bonsaiMissingFiles.isNotEmpty()) {
      Text(
        text = stringResource(R.string.img_folder, status.bonsaiDir),
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        fontFamily = FontFamily.Monospace,
      )
    }
  }
}

@Composable
private fun BackendStatusBlock(
  title: String,
  headline: String,
  ok: Boolean,
  warn: Boolean,
  icon: androidx.compose.ui.graphics.vector.ImageVector,
  content: @Composable () -> Unit,
) {
  val color = when {
    ok -> OlliteRTPrimary
    warn -> MaterialTheme.colorScheme.tertiary
    else -> MaterialTheme.colorScheme.onSurfaceVariant
  }
  Column(modifier = Modifier.fillMaxWidth()) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Icon(
        imageVector = icon,
        contentDescription = null,
        tint = color,
        modifier = Modifier.size(16.dp),
      )
      Spacer(modifier = Modifier.width(6.dp))
      Text(
        text = "$title · $headline",
        style = MaterialTheme.typography.labelLarge,
        color = color,
        modifier = Modifier.weight(1f),
      )
    }
    Column(modifier = Modifier.padding(start = 22.dp)) {
      content()
    }
  }
}

@Composable
private fun componentLabel(id: String): String = when (id) {
  "diffusion" -> stringResource(R.string.img_component_diffusion)
  "text_encoder" -> stringResource(R.string.img_component_text_encoder)
  "vae" -> stringResource(R.string.img_component_vae)
  else -> id
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GenerationControls(
  uiState: ImageGenUiState,
  sizes: List<Int>,
  maxSteps: Int,
  qwenActive: Boolean,
  backendReady: Boolean,
  showAdvanced: Boolean,
  negativePrompt: String,
  seedText: String,
  onBackendSelected: (ImageBackendChoice) -> Unit,
  onSizeSelected: (Int) -> Unit,
  onStepsChanged: (Int) -> Unit,
  onCfgSelected: (Float) -> Unit,
  onToggleAdvanced: () -> Unit,
  onNegativePromptChange: (String) -> Unit,
  onSeedChange: (String) -> Unit,
  isBackendReady: (ImageBackendChoice) -> Boolean,
) {
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(RoundedCornerShape(20.dp))
      .background(MaterialTheme.colorScheme.surfaceContainerLow)
      .padding(12.dp),
  ) {
    ControlLabel(R.string.img_label_backend)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      ImageBackendChoice.entries.forEach { choice ->
        FilterChip(
          selected = uiState.selectedBackend == choice,
          onClick = { onBackendSelected(choice) },
          enabled = choice == ImageBackendChoice.AUTO || isBackendReady(choice),
          label = { Text(stringResource(choice.labelResId)) },
        )
      }
    }

    ControlLabel(R.string.img_label_size)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      sizes.forEach { size ->
        FilterChip(
          selected = uiState.selectedSize == size,
          onClick = { onSizeSelected(size) },
          label = { Text("${size}×$size") },
        )
      }
    }

    Row(
      modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
      verticalAlignment = Alignment.CenterVertically,
    ) {
      Text(
        text = stringResource(R.string.img_label_steps),
        style = MaterialTheme.typography.labelLarge,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.weight(1f),
      )
      IconButton(
        onClick = { onStepsChanged(uiState.steps - 1) },
        enabled = uiState.steps > 1 && !uiState.isGeneratingImage,
      ) {
        Icon(imageVector = Icons.Outlined.Remove, contentDescription = stringResource(R.string.img_steps_decrease))
      }
      Text(
        text = uiState.steps.toString(),
        style = MaterialTheme.typography.titleMedium,
        color = MaterialTheme.colorScheme.onSurface,
        textAlign = TextAlign.Center,
        modifier = Modifier.width(36.dp),
      )
      IconButton(
        onClick = { onStepsChanged(uiState.steps + 1) },
        enabled = uiState.steps < maxSteps && !uiState.isGeneratingImage,
      ) {
        Icon(imageVector = Icons.Outlined.Add, contentDescription = stringResource(R.string.img_steps_increase))
      }
    }

    if (qwenActive) {
      ControlLabel(R.string.img_label_cfg)
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        CFG_SCALE_OPTIONS.forEach { scale ->
          FilterChip(
            selected = uiState.cfgScale == scale,
            onClick = { onCfgSelected(scale) },
            label = { Text(String.format(Locale.US, "%.1f", scale)) },
          )
        }
      }
    }

    TextButton(onClick = onToggleAdvanced) {
      Text(
        text = stringResource(
          if (showAdvanced) R.string.img_advanced_hide else R.string.img_advanced_show,
        ),
      )
    }
    if (showAdvanced) {
      if (qwenActive) {
        OutlinedTextField(
          value = negativePrompt,
          onValueChange = onNegativePromptChange,
          modifier = Modifier.fillMaxWidth(),
          placeholder = { Text(stringResource(R.string.img_negative_placeholder)) },
          maxLines = 2,
          enabled = !uiState.isGeneratingImage,
          shape = RoundedCornerShape(14.dp),
        )
        Spacer(modifier = Modifier.height(6.dp))
      }
      OutlinedTextField(
        value = seedText,
        onValueChange = { value -> onSeedChange(value.filter { it.isDigit() || it == '-' }) },
        modifier = Modifier.fillMaxWidth(),
        placeholder = { Text(stringResource(R.string.img_seed_placeholder)) },
        singleLine = true,
        enabled = !uiState.isGeneratingImage,
        shape = RoundedCornerShape(14.dp),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
      )
    }

    Text(
      text = stringResource(R.string.img_slow_hint),
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(top = 8.dp),
    )
    if (!backendReady) {
      Text(
        text = stringResource(R.string.img_backend_unavailable),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.error,
        modifier = Modifier.padding(top = 4.dp),
      )
    }
  }
}

@Composable
private fun ControlLabel(textRes: Int) {
  Text(
    text = stringResource(textRes),
    style = MaterialTheme.typography.labelLarge,
    color = MaterialTheme.colorScheme.onSurfaceVariant,
    modifier = Modifier.padding(top = 6.dp, bottom = 2.dp),
  )
}

@Composable
private fun GeneratingCard(elapsedSec: Long, size: Int, steps: Int) {
  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(RoundedCornerShape(20.dp))
      .background(MaterialTheme.colorScheme.surfaceContainerHigh)
      .padding(16.dp),
  ) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
      Spacer(modifier = Modifier.width(12.dp))
      Text(
        text = stringResource(R.string.img_generating_elapsed, formatElapsed(elapsedSec)),
        style = MaterialTheme.typography.bodyMedium,
        color = MaterialTheme.colorScheme.onSurface,
      )
    }
    Text(
      text = stringResource(R.string.img_generating_detail, size, steps),
      style = MaterialTheme.typography.labelSmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
      modifier = Modifier.padding(top = 6.dp),
    )
  }
}

@Composable
private fun GeneratedImageCard(
  image: GeneratedImage,
  onSave: (ByteArray) -> Unit,
) {
  val bitmap = remember(image.id, image.pngBytes) {
    image.pngBytes?.let { bytes ->
      runCatching { BitmapFactory.decodeByteArray(bytes, 0, bytes.size) }.getOrNull()
    }
  }

  Column(
    modifier = Modifier
      .fillMaxWidth()
      .clip(RoundedCornerShape(20.dp))
      .background(MaterialTheme.colorScheme.surfaceContainerHigh)
      .padding(12.dp),
  ) {
    Text(
      text = image.prompt,
      style = MaterialTheme.typography.bodyMedium,
      color = MaterialTheme.colorScheme.onSurface,
    )

    when {
      bitmap != null -> {
        Image(
          bitmap = bitmap.asImageBitmap(),
          contentDescription = image.prompt,
          contentScale = ContentScale.Fit,
          modifier = Modifier
            .fillMaxWidth()
            .padding(top = 8.dp)
            .clip(RoundedCornerShape(12.dp)),
        )
        Row(
          modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Text(
            text = String.format(
              Locale.US,
              "%dx%d · %.1fs",
              image.size ?: bitmap.width,
              image.size ?: bitmap.height,
              image.elapsedSeconds,
            ),
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
          )
          image.pngBytes?.let { bytes ->
            Row(
              modifier = Modifier.clickable { onSave(bytes) },
              verticalAlignment = Alignment.CenterVertically,
            ) {
              Icon(
                imageVector = Icons.Outlined.Download,
                contentDescription = stringResource(R.string.chat_image_save),
                tint = OlliteRTPrimary,
                modifier = Modifier.size(18.dp),
              )
              Spacer(modifier = Modifier.width(4.dp))
              Text(
                text = stringResource(R.string.chat_image_save),
                style = MaterialTheme.typography.labelMedium,
                color = OlliteRTPrimary,
              )
            }
          }
        }
      }
      image.error != null -> Text(
        text = image.error,
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.error,
        modifier = Modifier.padding(top = 8.dp),
      )
      else -> Box(
        modifier = Modifier.fillMaxWidth().height(180.dp).padding(top = 8.dp),
        contentAlignment = Alignment.Center,
      ) {
        Text(
          text = stringResource(R.string.chat_image_decode_failed),
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    }
  }
}

private fun formatElapsed(seconds: Long): String {
  val minutes = seconds / 60
  val secs = seconds % 60
  return String.format(Locale.US, "%02d:%02d", minutes, secs)
}

/**
 * Writes the PNG into the shared Pictures collection.
 *
 * On API 29+ the MediaStore insert needs no storage permission; older releases fall back
 * to the legacy external path.
 */
private fun savePngToGallery(context: Context, pngBytes: ByteArray) {
  val fileName = "ollitert_${System.currentTimeMillis()}.png"
  val values = ContentValues().apply {
    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
    put(MediaStore.Images.Media.MIME_TYPE, "image/png")
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
      put(
        MediaStore.Images.Media.RELATIVE_PATH,
        "${Environment.DIRECTORY_PICTURES}/OlliteRT",
      )
    }
  }
  val saved = try {
    val uri = context.contentResolver.insert(
      MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
      values,
    )
    if (uri == null) {
      false
    } else {
      context.contentResolver.openOutputStream(uri)?.use { it.write(pngBytes) } != null
    }
  } catch (e: IOException) {
    false
  } catch (e: SecurityException) {
    false
  }
  Toast.makeText(
    context,
    context.getString(if (saved) R.string.chat_image_saved else R.string.chat_image_save_failed),
    Toast.LENGTH_SHORT,
  ).show()
}
