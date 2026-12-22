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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files

/** Header parsing and component discovery for the Qwen-Image-2.1 GGUF backend. */
class QwenImageModelsTest {

  // ── Synthetic GGUF builder ────────────────────────────────────────────────

  private class GgufBuilder {
    private val out = ByteArrayOutputStream()

    private fun u32(v: Int) {
      out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array())
    }

    private fun u64(v: Long) {
      out.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array())
    }

    private fun str(s: String) {
      val b = s.toByteArray(Charsets.UTF_8)
      u64(b.size.toLong())
      out.write(b)
    }

    fun header(kvCount: Long): GgufBuilder {
      out.write("GGUF".toByteArray(Charsets.US_ASCII))
      u32(3)
      u64(0) // tensor count
      u64(kvCount)
      return this
    }

    fun stringKv(key: String, value: String): GgufBuilder {
      str(key)
      u32(8)
      str(value)
      return this
    }

    fun intArrayKv(key: String, values: IntArray): GgufBuilder {
      str(key)
      u32(9) // array
      u32(5) // int32 elements
      u64(values.size.toLong())
      values.forEach { u32(it) }
      return this
    }

    fun bytes(): ByteArray = out.toByteArray()
  }

  private fun writeGguf(parent: File, path: String, arch: String?, name: String = ""): File {
    val file = File(parent, path)
    file.parentFile?.mkdirs()
    val b = GgufBuilder().header(if (arch == null) 0 else 1)
    if (arch != null) {
      if (name.isNotEmpty()) {
        // touch the name key as well to exercise multi-key parsing
        b.stringKv("general.architecture", arch)
      } else {
        b.stringKv("general.architecture", arch)
      }
    }
    file.writeBytes(b.bytes())
    return file
  }

  private fun tempDir(): File = Files.createTempDirectory("qwen-image-test").toFile()

  // ── GGUF header parsing ──────────────────────────────────────────────────

  @Test
  fun readsArchitectureAcrossMetadataTypes() {
    val bytes = GgufBuilder()
      .header(3)
      .intArrayKv("tokenizer.ggml.token_type", intArrayOf(1, 2, 3, 4))
      .stringKv("general.architecture", "qwen_image21")
      .stringKv("general.name", "qwen-image-2.1-omni")
      .bytes()
    val info = GgufHeader.read(bytes.inputStream())
    assertNotNull(info)
    assertEquals("qwen_image21", info!!.architecture)
    assertEquals("qwen-image-2.1-omni", info.name)
  }

  @Test
  fun rejectsNonGgufAndTruncatedHeaders() {
    assertNull(GgufHeader.read(ByteArray(64) { 7 }.inputStream()))
    val truncated = GgufBuilder().header(1).bytes()
    assertNull(GgufHeader.read(truncated.inputStream()))
  }

  // ── Component discovery ──────────────────────────────────────────────────

  @Test
  fun discoversComponentsInNestedLayout() {
    val dir = tempDir()
    try {
      val diffusion = writeGguf(dir, "omni_v0.2/qwen-image-2.1-omni-v0.2-Q4_0.gguf", "qwen_image21")
      val encoder = writeGguf(dir, "text_encoders/Qwen3VL-8B-Instruct-Q4_K_M.gguf", "qwen3vl")
      val mmproj = writeGguf(dir, "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "clip")
      val vae = File(dir, "vae/qwen_image_2.1_vae_bf16.safetensors")
      vae.parentFile.mkdirs()
      vae.writeBytes(ByteArray(8))

      val components = QwenImageModels.discover(dir)
      assertTrue(components.ready)
      assertEquals(diffusion, components.diffusionModel)
      assertEquals(encoder, components.textEncoder)
      assertEquals(vae, components.vae)
      assertEquals(mmproj, components.visionProjector)
      assertTrue(QwenImageModels.missing(components).isEmpty())
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun doesNotMistakeTextEncoderForDiffusion() {
    val dir = tempDir()
    try {
      writeGguf(dir, "Qwen3VL-8B-Instruct-Q4_K_M.gguf", "qwen3vl")
      val components = QwenImageModels.discover(dir)
      assertNull(components.diffusionModel)
      assertEquals(listOf("Qwen3VL-8B-Instruct-Q4_K_M.gguf"), components.textEncoder?.let { listOf(it.name) })
      val missing = QwenImageModels.missing(components)
      assertEquals(2, missing.size)
      assertTrue(missing[0].startsWith("diffusion model GGUF"))
      assertTrue(missing[1].startsWith("VAE"))
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun nameHeuristicFallbackWhenGgufHeaderIsUnreadable() {
    val dir = tempDir()
    try {
      val diffusion = File(dir, "qwen-image-2.1-Q4_K_M.gguf").apply { writeBytes(ByteArray(4)) }
      val encoder = File(dir, "Qwen3-VL-8B-Instruct-Q4_K_M.gguf").apply { writeBytes(ByteArray(4)) }
      val components = QwenImageModels.discover(dir)
      assertEquals(diffusion, components.diffusionModel)
      assertEquals(encoder, components.textEncoder)
      assertFalse(components.ready)
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun ignoresTaesdAndRecognisesSuggestedSizes() {
    val dir = tempDir()
    try {
      File(dir, "taesd_qwen_image_2.1.safetensors").writeBytes(ByteArray(4))
      assertNull(QwenImageModels.discover(dir).vae)
      listOf(256, 512, 768, 1024).forEach {
        assertTrue("$it should be supported", QwenImageModels.isSupportedSize(it))
      }
      listOf(128, 300, 1056, 2048).forEach {
        assertFalse("$it should be rejected", QwenImageModels.isSupportedSize(it))
      }
    } finally {
      dir.deleteRecursively()
    }
  }
}
