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

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.ByteArrayInputStream
import javax.imageio.ImageIO

class PngEncoderTest {

  @Test
  fun encodesDecodableRgbPng() {
    // 2x2 sample: red, green / blue, white
    val rgb = byteArrayOf(
      0xFF.toByte(), 0x00, 0x00,
      0x00, 0xFF.toByte(), 0x00,
      0x00, 0x00, 0xFF.toByte(),
      0xFF.toByte(), 0xFF.toByte(), 0xFF.toByte(),
    )
    val png = PngEncoder.encodeRgb(rgb, 2, 2)
    // PNG signature
    assertArrayEquals(
      byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A),
      png.copyOfRange(0, 8),
    )
    val img = ImageIO.read(ByteArrayInputStream(png))
    assertEquals(2, img.width)
    assertEquals(2, img.height)
    assertEquals(0xFF0000, img.getRGB(0, 0) and 0xFFFFFF)
    assertEquals(0x00FF00, img.getRGB(1, 0) and 0xFFFFFF)
    assertEquals(0x0000FF, img.getRGB(0, 1) and 0xFFFFFF)
    assertEquals(0xFFFFFF, img.getRGB(1, 1) and 0xFFFFFF)
  }

  @Test(expected = IllegalArgumentException::class)
  fun rejectsMismatchedBufferLength() {
    PngEncoder.encodeRgb(ByteArray(10), 2, 2)
  }

  @Test(expected = IllegalArgumentException::class)
  fun rejectsZeroDimensions() {
    PngEncoder.encodeRgb(ByteArray(0), 0, 4)
  }
}
