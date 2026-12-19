/*
 * Copyright 2025 Google LLC
 * Modifications Copyright 2025-2026 @NightMean (https://github.com/NightMean)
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

package com.ollitert.llm.server.data.allowlist

import android.content.res.AssetManager
import android.util.Log

private const val TAG = "BundledModelSources"

/**
 * Asset filenames of every source that ships inside the APK.
 *
 * Adding a source here is not enough on its own: the file must also be copied into
 * `src/main/assets` by the `syncAllowlist` task in `app/build.gradle.kts`, and its repository
 * entry must be seeded in [RepositoryManager.seedBundledRepos] so
 * [com.ollitert.llm.server.data.model.Repository] metadata and precedence are recorded in
 * DataStore.
 */
val BUNDLED_SOURCE_ASSET_FILENAMES: List<String> =
  listOf(MODELSCOPE_ASSET_FILENAME, UNCENSORED_ASSET_FILENAME)

/**
 * Reads every bundled source into a `asset filename -> JSON text` map.
 *
 * A missing or unreadable asset is logged and skipped rather than failing the whole map, so one
 * broken bundle cannot hide the other sources. Callers treat a blank map as "no bundled sources".
 */
fun AssetManager.readBundledSourceAssets(): Map<String, String> {
  val assets = mutableMapOf<String, String>()
  for (filename in BUNDLED_SOURCE_ASSET_FILENAMES) {
    try {
      assets[filename] = open(filename).bufferedReader().use { it.readText() }
    } catch (e: Exception) {
      Log.w(TAG, "Failed to read bundled $filename", e)
    }
  }
  return assets
}
