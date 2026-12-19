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

import java.io.ByteArrayOutputStream
import java.util.zip.CRC32
import java.util.zip.Deflater

/**
 * Minimal 8-bit RGB PNG encoder (color type 2, filter 0 on every scanline).
 *
 * Pure JVM so it can be exercised in unit tests and avoids the extra RGB->ARGB
 * int array + Bitmap copy a `Bitmap.compress` round-trip would need for a
 * 512x512 frame. Output is a standards-compliant PNG (signature, IHDR, one
 * zlib-compressed IDAT, IEND).
 */
object PngEncoder {

  private val SIGNATURE = byteArrayOf(
    0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
  )

  /**
   * @param rgb row-major, 3 bytes per pixel (R, G, B), length must be width * height * 3
   */
  fun encodeRgb(rgb: ByteArray, width: Int, height: Int): ByteArray {
    require(width > 0 && height > 0) { "width and height must be positive: ${width}x$height" }
    require(rgb.size == width * height * 3) {
      "rgb has ${rgb.size} bytes, expected ${width * height * 3} for ${width}x$height"
    }

    // Raw image stream: each scanline is a filter byte (0 = None) followed by RGB pixels.
    val stride = width * 3
    val raw = ByteArray((stride + 1) * height)
    var outIdx = 0
    for (y in 0 until height) {
      raw[outIdx++] = 0 // filter type None
      rgb.copyInto(raw, outIdx, y * stride, (y + 1) * stride)
      outIdx += stride
    }

    val out = ByteArrayOutputStream(raw.size / 2 + 128)
    out.write(SIGNATURE)

    val ihdr = ByteArray(13)
    writeInt(ihdr, 0, width)
    writeInt(ihdr, 4, height)
    ihdr[8] = 8 // bit depth
    ihdr[9] = 2 // color type: truecolour RGB
    ihdr[10] = 0 // compression: deflate
    ihdr[11] = 0 // filter method
    ihdr[12] = 0 // interlace: none
    writeChunk(out, "IHDR", ihdr)

    writeChunk(out, "IDAT", zlib(raw))

    writeChunk(out, "IEND", ByteArray(0))
    return out.toByteArray()
  }

  private fun zlib(data: ByteArray): ByteArray {
    val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
    try {
      deflater.setInput(data)
      deflater.finish()
      val out = ByteArrayOutputStream(data.size / 4 + 64)
      val buf = ByteArray(16 * 1024)
      while (!deflater.finished()) {
        val n = deflater.deflate(buf)
        // deflate can return 0 while it needs more input; finish() guarantees
        // it eventually reports finished, but guard anyway.
        if (n > 0) out.write(buf, 0, n)
      }
      return out.toByteArray()
    } finally {
      deflater.end()
    }
  }

  private fun writeChunk(out: ByteArrayOutputStream, type: String, data: ByteArray) {
    val typeBytes = type.toByteArray(Charsets.US_ASCII)
    writeInt(out, data.size)
    out.write(typeBytes)
    out.write(data)
    val crc = CRC32()
    crc.update(typeBytes)
    crc.update(data)
    writeInt(out, crc.value.toInt())
  }

  private fun writeInt(out: ByteArrayOutputStream, v: Int) {
    out.write((v ushr 24) and 0xFF)
    out.write((v ushr 16) and 0xFF)
    out.write((v ushr 8) and 0xFF)
    out.write(v and 0xFF)
  }

  private fun writeInt(buf: ByteArray, offset: Int, v: Int) {
    buf[offset] = (v ushr 24).toByte()
    buf[offset + 1] = (v ushr 16).toByte()
    buf[offset + 2] = (v ushr 8).toByte()
    buf[offset + 3] = v.toByte()
  }
}
