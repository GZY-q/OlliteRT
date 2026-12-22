<div align="center">
  <img src="assets/Icons/OlliteRT_Logo_Icon_Stable.png" alt="OlliteRT Icon" width="120" />

  <h1>OlliteRT</h1>

  [**Quick Start**](#quick-start) | [**Screenshots**](#screenshots) | 
  [**Features**](#features) | [**Models**](#available-models) | [**Integrations**](#integrations) | [**API**](#api-endpoints) | [**FAQ**](#faq--troubleshooting) | 
  [**中文简介**](#中文简介) | [**Report a bug**](https://github.com/NightMean/ollitert/issues/new?template=01_bug_report.yml)

  <p><strong>Turn your Android phone into an OpenAI-compatible API LLM server — fully local, private, and open source</strong></p>

  <div>
    <a href="https://github.com/NightMean/ollitert/releases/latest"><img src="https://img.shields.io/github/v/release/NightMean/ollitert?include_prereleases&style=flat" alt="GitHub Release" /></a>
    <a href="https://github.com/NightMean/ollitert/releases"><img src="https://img.shields.io/github/downloads/NightMean/ollitert/total?style=flat" alt="Downloads" /></a>
    <a href="https://www.buymeacoffee.com/nightmean"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee" /></a>
    <br />
    <img src="https://img.shields.io/badge/OpenAI_Compatible-412991?logo=openai&logoColor=white" alt="OpenAI Compatible" />
    <img src="https://img.shields.io/badge/Anthropic_Compatible-D97757?logo=anthropic&logoColor=white" alt="Anthropic Compatible" />
    <br />  
    <img src="https://img.shields.io/badge/Android_12+-34A853?logo=android&logoColor=white" alt="Android 12+" />
    <a href="LICENSE"><img src="https://img.shields.io/github/license/NightMean/ollitert?style=flat" alt="License" /></a>
  </div>

</div>
<h1></h1>


## What is OlliteRT?

**Think of it as [Ollama](https://ollama.com) for Android.** Pick a model, tap Start, and your phone becomes an LLM server — runs LLMs on your mobile GPU/CPU via Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime and serves them as a standard [OpenAI-compatible HTTP API](https://platform.openai.com/docs/api-reference) on your local network.

**No cloud. No API keys. No subscriptions. Just your phone.**

## 中文简介

**把 OlliteRT 理解为安卓版的 [Ollama](https://ollama.com)**：选择模型、点击启动，手机即变成一台 LLM 服务器。它基于 Google 的 [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) 在手机 GPU/CPU 上本地运行模型，并以 [OpenAI 兼容 HTTP API](https://platform.openai.com/docs/api-reference) 的形式在局域网内提供服务 —— 不经过云端，不需要 API Key，不依赖订阅。

本次更新新增的能力：

- **端侧文生图（PoC）** —— 应用底部新增「生图」页，并在「模型」页顶部显示图片模型就绪状态卡片，可直接在手机上输入提示词、选择后端/尺寸/步数/CFG 生图并保存到相册；同样可通过 `POST /v1/images/generations` 调用。支持 Bonsai Image 4B（LiteRT `.tflite` 计算图）以及 **Qwen-Image-2.1-Omni GGUF**（stable-diffusion.cpp 原生后端，需 GGUF 去噪器 + Qwen3-VL-8B 文本编码器 GGUF + Qwen-Image-2.1 VAE 推送到应用目录；详见 [API 文档](docs/api/API.md)）
- **内置国内模型源** —— 新增 ModelScope 国内加速源与 Uncensored 社区源，安装后自动启用；国内源优先，下载走阿里云 CDN
- **LiteRT-LM 0.19.1** —— 升级运行时，支持 MNN-Pocket-0.3B 等新模型；推测解码改为按引擎配置
- **简体中文界面** —— 新增 `values-zh-rCN` 完整翻译，跟随系统语言切换

## Keywords / 关键词

OlliteRT 是一款 Android 端侧大模型与本地 AI 服务器，支持离线推理、OpenAI 兼容接口与手机端文生图；以下关键词便于在搜索引擎与 GitHub 中发现本项目：

- **中文关键词**：端侧大模型、安卓本地大模型、手机大模型服务器、离线 AI、本地推理、私有化部署、无 API Key、OpenAI 兼容 API、Anthropic 兼容、局域网 LLM 服务、自托管大模型、移动端 AI、文生图、Qwen-Image、GGUF、LiteRT-LM、ModelScope 国内模型源、Gemma、DeepSeek-R1、Qwen、Jetpack Compose
- **English keywords**: Android LLM server, on-device LLM, local LLM, offline AI, private AI server, OpenAI-compatible API, Anthropic Messages API, LiteRT-LM, edge AI, mobile inference, self-hosted LLM, Android text-to-image, Qwen-Image-2.1-Omni, GGUF, Bonsai Image 4B, stable-diffusion.cpp, Gemma 4, Qwen 2.5, DeepSeek-R1, ModelScope, Hugging Face, Jetpack Compose

## Features
- **Multi-model Support** — Browse and download models from Hugging Face or ModelScope, import local `.litertlm` files, or add custom model sources via JSON file or URL. Three built-in sources (ModelScope CN, Official, Uncensored community) are bundled; the CN source is prioritized so downloads use the domestic CDN
- **Multimodal & Reasoning** — Vision, audio, thinking, streaming support, and tool calling (experimental) for capable models
- **On-device Image Generation (PoC)** — a dedicated **Image** tab (plus an image-model status card on the Models tab) shows backend readiness, lets you pick backend / size / steps / CFG / seed, generate on the phone and save results to the gallery; `POST /v1/images/generations` exposes the same pipelines. Runs either the Bonsai Image 4B pipeline (LiteRT `.tflite` graphs) or **Qwen-Image-2.1-Omni GGUF** (native stable-diffusion.cpp backend; denoiser GGUF + Qwen3-VL-8B text encoder GGUF + Qwen-Image-2.1 VAE pushed to the app's files dir; see [API docs](docs/api/API.md))
- **Simplified Chinese UI** — Full `values-zh-rCN` translations that follow the system locale
- **Benchmark Built-in** — Test and compare models on your device to find the best fit for your hardware
- **Activity Logs** — Detailed request/response logs with search, filtering, and JSON highlighting
- **Always On, Low Power** — Configurable auto-start on boot, sips ~5-10W vs 300W+ for a GPU server — perfect for that old phone in your drawer*
- **Highly Configurable** — Per-model inference settings, GPU/CPU accelerator, idle model unload, listener scope, client IP access rules, bearer token auth, and more
- **Model & Server Monitoring** — Live stats dashboard, optional movable floating monitor for live background metrics, [Prometheus metrics](docs/integrations/PROMETHEUS.md) for Grafana, and [Home Assistant REST API](docs/integrations/HOME_ASSISTANT.md) for remote server control
- **Broad Compatibility** — Home Assistant, Open WebUI, OpenClaw, Python, curl — if it talks to OpenAI, it works

> [!NOTE]
> Home Assistant currently requires a custom integration such as [Extended OpenAI Conversation](https://github.com/jekalmin/extended_openai_conversation) or [Local OpenAI LLM](https://github.com/skye-harris/hass_local_openai_llm) and [OpenAI STT](https://github.com/NightMean/OpenAI_STT_HASS) for voice commands — see the [Home Assistant client setup](docs/CLIENT_SETUP.md#home-assistant)

<sub>* I am not responsible for any swollen batteries, crispy phones, or spontaneous pocket warmers. Please don't run your LLM on your phone while it's under your pillow. You've been warned.</sub>


## Screenshots

<p align="center">
  <img src="assets/Screenshots/OlliteRT_Screen_Models.png" width="23%" alt="Models" />
  <img src="assets/Screenshots/OlliteRT_Screen_Models_Inference.png" width="23%" alt="Inference" />  
  <img src="assets/Screenshots/OlliteRT_Screen_Status.png" width="23%" alt="Status" />
  <img src="assets/Screenshots/OlliteRT_Screen_Logs.png" width="23%" alt="Logs" />
</p>

## Quick Start

1. **Download & install** the APK
   <br><a href="https://github.com/NightMean/ollitert/releases/latest"><img src="assets/Github/Download_Get_it_on_Github.png" alt="Get it on GitHub" height="45" /></a>
2. **Download a model** — **Gemma 4 E2B** is recommended for most devices (2.4 GB, runs on 8 GB RAM)
3. **Start the server** — Tap the Start Server button on the downloaded model card
4. **Configure your client** — Use the endpoint shown on the Status screen (e.g. `http://PHONE_IP:8000/v1`) with any OpenAI-compatible client — Open WebUI, OpenClaw, Home Assistant, Python, etc. See **[Client Setup](docs/CLIENT_SETUP.md)** for detailed guides.

> [!IMPORTANT]
> Requires: Android 12+ · **arm64-v8a** device · 6 GB RAM minimum · 8 GB+ recommended for multimodal models (see [model table](#available-models))

## Available Models

| Model | Size | Min RAM | Context | Capabilities |
|:------|-----:|--------:|--------:|:-------------|
| **Gemma 4 E2B** ⭐ | 2.4 GB | 8 GB | 32K | Text · Vision · Audio · Thinking · Tools · MTP |
| **Gemma 4 E4B** ⭐ | 3.4 GB | 12 GB | 32K | Text · Vision · Audio · Thinking · Tools · MTP |
| **Gemma 3n E2B** | 3.4 GB | 8 GB | 4K | Text · Vision · Audio |
| **Gemma 3n E4B** | 4.6 GB | 12 GB | 4K | Text · Vision · Audio |
| **Gemma 3 1B** | 0.5 GB | 6 GB | 1K | Text |
| **MNN-Pocket-0.3B** | 305 MB | 4 GB | 4K | Text · Tools (text-mode) |
| **Qwen 2.5 1.5B** | 1.5 GB | 6 GB | 4K | Text |
| **DeepSeek-R1 1.5B** | 1.7 GB | 6 GB | 4K | Text |

⭐ Recommended — E2B for most devices, E4B for high-end

> [!NOTE]
> Tool calling is experimental and may not always be reliable due to model limitations.

See the **[Model Guide](docs/MODELS.md)** for recommendations, capability details, and import instructions.

## Integrations

- **[Prometheus metrics](docs/integrations/PROMETHEUS.md)** — `/metrics` endpoint with 29 metrics for Grafana, Datadog, etc.
- **[Home Assistant REST API](docs/integrations/HOME_ASSISTANT.md)** — monitor server status, control model, update settings remotely

## API Endpoints

<details>
<summary><strong>Available endpoints — click to expand</strong></summary>

| Method | Endpoint | Description |
|:-------|:---------|:------------|
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions API (streaming + non-streaming) |
| `POST` | `/v1/completions` | OpenAI Completions API |
| `POST` | `/v1/responses` | OpenAI Responses API |
| `POST` | `/v1/messages` | Anthropic Messages API (streaming + non-streaming) |
| `POST` | `/v1/messages/count_tokens` | Anthropic input-token estimator |
| `POST` | `/v1/audio/transcriptions` | Audio transcription |
| `POST` | `/v1/images/generations` | On-device text-to-image (PoC, Bonsai Image 4B or Qwen-Image-2.1-Omni GGUF; model files pushed manually) |
| `GET`  | `/v1/models` | List available models |
| `GET`  | `/v1/models/{id}` | Get detail for a specific model |
| `GET`  | `/` or `/v1` | Server info (version, status, endpoints) |
| `GET`  | `/health` | Health check (with optional `?metrics=true`) |
| `GET`  | `/metrics` | Prometheus metrics |
| `GET`  | `/ping` | Simple liveness check |
| `GET`  | `/v1/server/config` | Read model and server configuration |
| `POST` | `/v1/server/config` | Update model and server configuration |

</details>

Full API docs and examples: **[docs/api/API.md](docs/api/API.md)**

## Limitations

<details>
<summary><strong>Known limitations — click to expand</strong></summary>

- **arm64-v8a only** — other architectures (armeabi-v7a, x86, x86_64) are not supported. The LiteRT runtime ships native libraries for x86_64 but they crash on Android emulators due to unsupported CPU instructions. Nearly all Android devices from 2017+ are arm64-v8a.
- **Single model, single request** — one model loaded at a time, requests queue sequentially (LiteRT SDK limitation). On-demand model loading via client requests is planned for a future release.
- **Tool calling is model-dependent** — Native tool calling requires models trained for function calling (such as Gemma 4). For models that don't support native tool calling, you can disable **Tool Schema Injection** in settings to use prompt-based fallback parsing instead.
- **Token counts are estimated** — the LiteRT runtime doesn't expose a tokenizer API, so counts are approximated using character length ÷ 4. Reasonably accurate for English text, less so for code or multilingual content.
- **Imported models are copied to app storage** — when importing a model from your device, the file is copied rather than moved. You can delete the original after import to reclaim space.
- **No GGUF support for LLM models** — LLM inference only supports `.litertlm` models (LiteRT runtime limitation). Models are available from the [LiteRT Community on HuggingFace](https://huggingface.co/litert-community). Advanced users can convert HuggingFace models to `.litertlm` using Google's [`litert-torch`](https://github.com/google-ai-edge/litert-torch) tooling (Linux, 32GB+ RAM required). The Qwen-Image-2.1-Omni **image generation** backend does use GGUF files through stable-diffusion.cpp (see [API docs](docs/api/API.md)).
- **LiteRT runtime constraints** — OlliteRT is built on Google's [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) runtime, optimized for mobile. Features like logprobs, grammar-based output constraints, repetition penalties, and LoRA adapters are not available.

</details>

## FAQ & Troubleshooting

- **[FAQ](docs/FAQ.md)** — Model support, privacy, battery, architecture, tool calling
- **[Troubleshooting](docs/TROUBLESHOOTING.md)** — Connection issues, performance, crashes, auto-start, storage

## Privacy & Security

- **[Privacy Policy](docs/PRIVACY_POLICY.md)** — no data is collected, no telemetry, no analytics
- **[Security Guide](docs/SECURITY.md)** — bearer token auth, network exposure, HTTPS, securing your server

## Contributing

- Found a bug? [Report it here](https://github.com/NightMean/ollitert/issues/new?template=01_bug_report.yml)
- Want to request a feature? [Open an issue](https://github.com/NightMean/ollitert/issues/new)

## Building from Source

- **[Building](docs/BUILDING.md)** — build instructions, signing setup, lint, and tests
- **[Architecture](docs/ARCHITECTURE.md)** — package structure, request flow, and dependency list

Product flavors — all installable side-by-side:

| Flavor | Icon | Purpose |
|:-------|:----:|:--------|
| `stable` | <img src="assets/Icons/OlliteRT_Logo_Icon_Stable.png" width="28" /> | Stable release |
| `beta` | <img src="assets/Icons/OlliteRT_Logo_Icon_Beta.png" width="28" /> | Beta testing |
| `dev` | <img src="assets/Icons/OlliteRT_Logo_Icon_Dev.png" width="28" /> | Local development |

## Support the Project

What happens on your phone stays on your phone. If that matters to you, consider supporting OlliteRT.

<p align="center">
  <a href="https://github.com/sponsors/NightMean"><img src="https://img.shields.io/badge/Sponsor-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white" /></a>&nbsp;
  <a href="https://www.buymeacoffee.com/nightmean"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" /></a>&nbsp;
  <a href="https://ko-fi.com/nightmean"><img src="https://img.shields.io/badge/Ko--fi-FF5E5B?style=for-the-badge&logo=kofi&logoColor=white" /></a>
</p>

## Credits

- **[Google AI Edge Gallery](https://github.com/google-ai-edge/gallery)** — Original project this was built upon
- **[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)** — Google's on-device AI runtime
- **[Ktor](https://ktor.io/)** — Coroutine-based HTTP server framework

## License

Licensed under the [Apache License 2.0](LICENSE).

