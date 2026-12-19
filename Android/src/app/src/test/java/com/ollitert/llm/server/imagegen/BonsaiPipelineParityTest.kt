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

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

/**
 * Parity tests for the ported Bonsai pipeline, against the same artifacts that validated
 * the reference Android app: the 26-case Python-tokenizer golden set (`tok_golden.json`)
 * and the repo's own `pipeline_meta.json` + tokenizer tables under `/image_models/bonsai/`.
 *
 * The original device fixtures (`device_fixtures`, `fixtures256`) are not in this repo, so
 * those comparisons are not ported; everything checkable with the shipped files is.
 */
class BonsaiPipelineParityTest {

  private val dataDir: File? = listOf(
    File("../../../image_models/bonsai"),
    File("../../image_models/bonsai"),
    File("image_models/bonsai"),
  ).firstOrNull { it.isDirectory }

  private val golden: String? = javaClass.classLoader?.getResource("tok_golden.json")?.readText()

  private fun requireTokenizer(): QwenTokenizer {
    val dir = dataDir
    assumeTrue("image_models/bonsai not found next to the repo checkout", dir != null)
    val vocab = File(dir, "vocab.json")
    val merges = File(dir, "merges.txt")
    assumeTrue("tokenizer tables missing", vocab.exists() && merges.exists())
    return QwenTokenizer(vocab.inputStream(), merges.inputStream())
  }

  private fun requireMeta(): JSONObject {
    val dir = dataDir
    assumeTrue("image_models/bonsai not found", dir != null)
    val meta = File(dir, "pipeline_meta.json")
    assumeTrue("pipeline_meta.json missing", meta.exists())
    return JSONObject(meta.readText())
  }

  // ── Tokenizer ─────────────────────────────────────────────────────────────

  @Test
  fun tokenizerMatchesPythonGolden() {
    assumeTrue(golden != null)
    val tok = requireTokenizer()
    val g = JSONObject(golden!!)
    val cases = g.getJSONArray("cases")
    for (i in 0 until cases.length()) {
      val c = cases.getJSONObject(i)
      val want = c.getJSONArray("body_ids").let { a -> IntArray(a.length()) { a.getInt(it) } }
      val got = tok.encode("user\n" + c.getString("prompt"))
      assertEquals("case $i: ${c.getString("prompt").take(40)}", want.toList(), got.toList())
    }

    // full padded encode on case 0
    val c0 = cases.getJSONObject(0)
    val enc = tok.encodePrompt(c0.getString("prompt"))
    val body = c0.getJSONArray("body_ids")
    val suffix = g.getJSONArray("suffix")
    val real = 1 + body.length() + suffix.length()
    assertEquals(256, enc.ids.size)
    assertEquals(g.getInt("im_start"), enc.ids[0])
    assertEquals(g.getInt("pad"), enc.ids[real])
    assertEquals(1, enc.mask[real - 1])
    assertEquals(0, enc.mask[real])
  }

  /** "a" then " a" repeated: one token each, so the prompt has exactly [n] tokens. */
  private fun prompt(n: Int) = "a" + " a".repeat(n - 1)

  @Test
  fun promptRulesMatchTheEncodeCut() {
    val tok = requireTokenizer()
    assertEquals(PromptRules.EMPTY_TEXT, PromptRules.refusal("", tok))
    assertEquals(PromptRules.EMPTY_TEXT, PromptRules.refusal(" \n\t ", tok))
    assertEquals(0, PromptRules.count("   ", tok).tokens)

    assertEquals(246, PromptRules.MAX_BODY_TOKENS)
    val max = PromptRules.count("x", tok).max
    assertEquals(244, max) // "user\n" is 2 tokens

    val atMax = PromptRules.count(prompt(max), tok)
    assertEquals(max, atMax.tokens)
    assertTrue(atMax.fits)
    assertNull(PromptRules.refusal(prompt(max), tok))
    assertEquals(PromptRules.MAX_BODY_TOKENS, tok.encodePrompt(prompt(max)).promptTokenCount)

    val over = PromptRules.count(prompt(max + 1), tok)
    assertFalse(over.fits)
    assertEquals(PromptRules.tooLongText(over), PromptRules.refusal(prompt(max + 1), tok))
    // encodePrompt would have dropped the last token of an over-long prompt
    assertEquals(PromptRules.MAX_BODY_TOKENS, tok.encodePrompt(prompt(max + 1)).promptTokenCount)
  }

  // ── Host math ─────────────────────────────────────────────────────────────

  @Test
  fun noiseMatchesTheIOSStream() {
    val swiftFirst8 = floatArrayOf(
      4.147197604e-01f, 6.526812315e-01f, -8.918862343e-01f, 1.326833606e+00f,
      1.729593039e+00f, -1.883416772e+00f, 5.456204414e-01f, -1.656835794e+00f,
    )
    val swiftLast = 2.426872700e-01f
    val n = BonsaiMath.noise(42)
    assertEquals(1024 * 128, n.size)
    for (i in swiftFirst8.indices) assertEquals("noise[$i]", swiftFirst8[i], n[i], 1e-7f)
    assertEquals("noise[last]", swiftLast, n[n.size - 1], 1e-7f)
    assertEquals(n.toList(), BonsaiMath.noise(42).toList())
    assertTrue(n.toList() != BonsaiMath.noise(43).toList())
    // 256x256 takes the head of the 512x512 stream
    assertEquals(BonsaiMath.noise(7).copyOf(256 * 128).toList(), BonsaiMath.noise(7, 256).toList())
  }

  @Test
  fun sigmasDependOnTokenCountAndDecreaseMonotonically() {
    val s256 = BonsaiMath.sigmas(4, 256)
    val s1024 = BonsaiMath.sigmas(4, 1024)
    assertEquals(5, s256.size)
    for (s in listOf(s256, s1024)) {
      // schedule is [sigma_0 .. sigma_{steps-1}, 0] — the final entry is the noiseless target
      for (i in 0 until 4) assertTrue("sigma[$i]=${s[i]}", s[i] > 0f && s[i] <= 1f)
      assertEquals(0f, s[4], 0f)
      for (i in 0 until s.size - 1) assertTrue("sigma should decrease", s[i] > s[i + 1])
    }
    assertTrue("mu depends on token count", s256[1] != s1024[1])
  }

  @Test
  fun positionIdsHaveExpectedLayout() {
    assertEquals(1024 * 4, BonsaiMath.imgIds().size)
    assertEquals(256 * 4, BonsaiMath.txtIds().size)
    assertEquals(256 * 4, BonsaiMath.imgIds(16).size)
    // at 256x256 img_ids and txt_ids share the shape but not the values
    assertTrue(!BonsaiMath.imgIds(16).contentEquals(BonsaiMath.txtIds()))
    // unpatchify maps (grid*grid, 128) -> (32, 2*grid, 2*grid)
    val grid = 16
    val lat = FloatArray(grid * grid * BonsaiMath.PACKED_CHANNELS) { 0.5f }
    val z = BonsaiMath.unpatchify(lat, FloatArray(128) { 2f }, FloatArray(128) { 1f }, grid)
    assertEquals(32 * 32 * 32, z.size)
    assertTrue(z.all { kotlin.math.abs(it - 2f) < 1e-6f })
  }

  // ── Graph selection against the shipped pipeline_meta.json ───────────────

  @Test
  fun pipelineMetaDeclaresBothSizesAndResolvesGraphNames() {
    val meta = requireMeta()
    assertEquals(listOf(256, 512), BonsaiModels.declaredSizes(meta))
    assertEquals(
      listOf("textenc_int4.tflite", "dit_256_int4b32.tflite", "vae_dec_256_fp32.tflite"),
      BonsaiModels.graphsForSize(meta, 256),
    )
    assertEquals(
      listOf("textenc_int4.tflite", "dit_int4b32.tflite", "vae_dec_fp32.tflite"),
      BonsaiModels.graphsForSize(meta, 512),
    )
    // nothing pushed yet -> every declared graph is reported missing, nothing is ready
    val emptyDir = Files.createTempDirectory("bonsai-empty").toFile()
    try {
      assertEquals(5, BonsaiPipeline.missingFiles(emptyDir, meta).size)
      assertTrue(BonsaiPipeline.readySizes(emptyDir, meta).isEmpty())
      // _fixed siblings are accepted as a substitute for the published name
      File(emptyDir, "textenc_int4_fixed.tflite").writeBytes(ByteArray(0))
      File(emptyDir, "dit_256_int4b32_fixed.tflite").writeBytes(ByteArray(0))
      File(emptyDir, "vae_dec_256_fp32_fixed.tflite").writeBytes(ByteArray(0))
      assertEquals(listOf(256), BonsaiPipeline.readySizes(emptyDir, meta))
    } finally {
      emptyDir.deleteRecursively()
    }
  }
}
