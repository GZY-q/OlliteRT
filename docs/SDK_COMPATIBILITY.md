# SDK Compatibility

OlliteRT bundles Google's [LiteRT LM](https://github.com/google-ai-edge/LiteRT-LM) runtime for on-device inference. The SDK version determines which `.litertlm` models the app can run — newer models may require a newer SDK (and therefore an app update) to work. See [LiteRT LM releases](https://github.com/google-ai-edge/LiteRT-LM/releases) for the SDK changelog.


## Version Matrix

| OlliteRT | LiteRT LM SDK |
|:---------|:--------------|
| 0.9.0 – 0.9.5 | 0.10.0 |
| 0.9.6 | 0.11.0 |
| 0.9.7 | 0.16.1 |
| 0.9.8+ | 0.19.1 |

### 0.19.1 migration notes

Bumping from 0.16.1 to 0.19.1 hit one compile break and one behaviour change:

- `Capabilities(path).hasSpeculativeDecodingSupport()` was removed. `LiteRtEngineFactory` now probes `ModelInfo.from(path)` and casts to `LlmCapability`. `ModelInfo` also exposes `minRuntimeVersion()`, which is a cheaper pre-flight check than letting a load fail.
- Speculative decoding moved off the process-global `ExperimentalFlags.enableSpeculativeDecoding` and onto `EngineConfig.speculativeDecodingConfig`. The engine path now passes `SpeculativeDecodingConfig(ON/OFF)` per engine instead of flipping the global flag around construction. The flag is still used by the benchmark path, because `benchmark()` has no equivalent parameter.

