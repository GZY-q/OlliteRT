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

import java.io.BufferedInputStream
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Minimal GGUF metadata reader — enough to identify a file's architecture without
 * touching its tensor data (a 4 GB checkpoint has a few KB of header).
 *
 * Used by [QwenImageModels] to tell the Qwen-Image denoiser GGUF apart from a
 * Qwen3-VL text-encoder GGUF placed in the same directory, instead of trusting
 * file names alone. Supports little-endian GGUF v2/v3, the versions written by
 * stable-diffusion.cpp / llama.cpp conversions. Any malformed or truncated
 * header returns null so callers can fall back to name heuristics.
 */
object GgufHeader {

  private const val MAGIC = 0x46554747 // "GGUF" little-endian
  private const val MAX_STRING_BYTES = 1 shl 20
  private const val MAX_ARRAY_ELEMENTS = 1L shl 22
  private const val MAX_METADATA_ENTRIES = 65_536

  data class Info(val architecture: String?, val name: String?)

  fun read(file: File): Info? = try {
    BufferedInputStream(file.inputStream(), 64 * 1024).use { read(it) }
  } catch (_: Exception) {
    null
  }

  /** Parses the metadata block from [input]; malformed or truncated input returns null. */
  fun read(input: InputStream): Info? = try {
    parse(input)
  } catch (_: Exception) {
    null
  }

  private fun parse(input: InputStream): Info? {
    val magic = readIntLe(input)
    if (magic != MAGIC) return null
    val version = readIntLe(input)
    if (version < 2 || version > 3) return null
    skipFully(input, 8) // tensor_count (uint64) — not needed
    val kvCount = readLongLe(input)
    if (kvCount < 0 || kvCount > MAX_METADATA_ENTRIES) return null

    var architecture: String? = null
    var name: String? = null
    var i = 0L
    while (i < kvCount) {
      val key = readString(input) ?: return Info(architecture, name)
      val type = readIntLe(input)
      when {
        key == "general.architecture" && type == TYPE_STRING -> {
          architecture = readString(input)
        }
        key == "general.name" && type == TYPE_STRING -> {
          name = readString(input)
        }
        else -> if (!skipValue(input, type, 0)) return Info(architecture, name)
      }
      if (architecture != null && name != null) return Info(architecture, name)
      i++
    }
    return Info(architecture, name)
  }

  private const val TYPE_UINT8 = 0
  private const val TYPE_INT8 = 1
  private const val TYPE_UINT16 = 2
  private const val TYPE_INT16 = 3
  private const val TYPE_UINT32 = 4
  private const val TYPE_INT32 = 5
  private const val TYPE_FLOAT32 = 6
  private const val TYPE_BOOL = 7
  private const val TYPE_STRING = 8
  private const val TYPE_ARRAY = 9
  private const val TYPE_UINT64 = 10
  private const val TYPE_INT64 = 11
  private const val TYPE_FLOAT64 = 12

  private fun scalarSize(type: Int): Int = when (type) {
    TYPE_UINT8, TYPE_INT8, TYPE_BOOL -> 1
    TYPE_UINT16, TYPE_INT16 -> 2
    TYPE_UINT32, TYPE_INT32, TYPE_FLOAT32 -> 4
    TYPE_UINT64, TYPE_INT64, TYPE_FLOAT64 -> 8
    else -> -1
  }

  /** Skips one metadata value; returns false when the stream cannot be followed. */
  private fun skipValue(input: InputStream, type: Int, depth: Int): Boolean {
    if (type == TYPE_STRING) {
      val length = readLongLe(input)
      if (length < 0 || length > MAX_STRING_BYTES) return false
      skipFully(input, length)
      return true
    }
    if (type == TYPE_ARRAY) {
      if (depth > 1) return false
      val elementType = readIntLe(input)
      val count = readLongLe(input)
      if (count < 0 || count > MAX_ARRAY_ELEMENTS) return false
      if (elementType == TYPE_STRING) {
        var i = 0L
        while (i < count) {
          val length = readLongLe(input)
          if (length < 0 || length > MAX_STRING_BYTES) return false
          skipFully(input, length)
          i++
        }
        return true
      }
      val size = scalarSize(elementType)
      if (size < 0) return skipValueNested(input, elementType, count, depth)
      skipFully(input, count * size)
      return true
    }
    val size = scalarSize(type)
    if (size < 0) return false
    skipFully(input, size.toLong())
    return true
  }

  private fun skipValueNested(input: InputStream, elementType: Int, count: Long, depth: Int): Boolean {
    var i = 0L
    while (i < count) {
      if (!skipValue(input, elementType, depth + 1)) return false
      i++
    }
    return true
  }

  private fun readString(input: InputStream): String? {
    val length = readLongLe(input)
    if (length < 0 || length > MAX_STRING_BYTES) return null
    val bytes = ByteArray(length.toInt())
    readFully(input, bytes)
    return String(bytes, Charsets.UTF_8)
  }

  private fun readIntLe(input: InputStream): Int {
    val buf = ByteArray(4)
    readFully(input, buf)
    return ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).int
  }

  private fun readLongLe(input: InputStream): Long {
    val buf = ByteArray(8)
    readFully(input, buf)
    return ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN).long
  }

  private fun readFully(input: InputStream, buf: ByteArray) {
    var off = 0
    while (off < buf.size) {
      val n = input.read(buf, off, buf.size - off)
      if (n < 0) throw EOFException()
      off += n
    }
  }

  private fun skipFully(input: InputStream, count: Long) {
    var remaining = count
    while (remaining > 0) {
      val skipped = input.skip(remaining)
      if (skipped > 0) {
        remaining -= skipped
      } else {
        if (input.read() < 0) throw EOFException()
        remaining--
      }
    }
  }
}
