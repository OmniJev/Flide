<p align="center">
  <img alt="Flide: Extremely Fast Decision Inference with Exact State Forking" src=".github/assets/banner.svg" width="100%">
</p>

<p align="center"><b>English</b> · <a href=".github/assets/README_zh.md">简体中文</a> · <a href=".github/assets/README_ja.md">日本語</a> · <a href=".github/assets/README_ko.md">한국어</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.42148"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://pypi.org/project/flide/"><img alt="PyPI" src="https://img.shields.io/pypi/v/flide?style=flat-square&logo=pypi&logoColor=white&color=3A86FF"></a>
  <a href="https://hub.docker.com/r/omnijev/flide"><img alt="Docker" src="https://img.shields.io/docker/pulls/omnijev/flide?style=flat-square&logo=docker&logoColor=white&color=2496ED"></a>
  <a href="https://flide.org"><img alt="Website" src="https://img.shields.io/badge/Website-flide.org-00A890?style=flat-square&logo=googlechrome&logoColor=white"></a>
  <a href="https://docs.flide.org"><img alt="Docs" src="https://img.shields.io/badge/Docs-latest-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white"></a>
  <a href="https://www.reddit.com/r/FlideCommunity/"><img alt="Reddit" src="https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://docs.flide.org/install/"><img alt="NVIDIA" src="https://img.shields.io/badge/NVIDIA-CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white"></a>
  <a href="https://docs.flide.org/install/#amd-gpus"><img alt="AMD" src="https://img.shields.io/badge/AMD-ROCm-ED1C24?style=flat-square&logo=amd&logoColor=white"></a>
  <a href="https://docs.flide.org/install/#macs"><img alt="Apple silicon" src="https://img.shields.io/badge/Apple_silicon-MLX-000000?style=flat-square&logo=apple&logoColor=white"></a>
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-F28E2B?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.14%20%7C%202.15-5B6680?style=flat-square&logo=pytorch&logoColor=white"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-EF476F?style=flat-square&logo=apache&logoColor=white"></a>
</p>

<p align="center"><a href="#-news">News</a> · <a href="#quick-start">Quick start</a> · <a href="#models">Models</a> · <a href="#options">Options</a> · <a href="#-community">Community</a></p>

[Flide](https://docs.flide.org) is fast inference infrastructure for Jev-style decision models. With exact state forking it is up to 9.5 times faster than vLLM and SGLang, and every answer is the one the model gives the question alone. It serves the Jev `/v1/systemone` API.

<p align="center">
  <img alt="9.5 times faster than vLLM and SGLang; exact state forking; extremely fast" src=".github/assets/highlights.svg" width="100%">
</p>

<p align="center">
  <img alt="One state forked into three questions, each answered in one forward pass" src=".github/assets/answers.svg" width="100%">
</p>


## 🔥 News

- 🧩 **2026-12-28** We added Fish Audio's live turn detection [Fish ATD](https://docs.flide.org/models/fish_atd/) in Flide 0.2.6.post1, 19 times as fast as its release on 32 streams.
- 🧩 **2026-12-24** We added information extraction with [Vela 3](https://docs.flide.org/models/vela3/), up to 10.3 times as fast as its release, and NVIDIA's [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) in Flide 0.2.6.
- ⚡ **2026-12-18** We added [d3 v3.1](https://huggingface.co/vllm-sr/d3), [APUS Reflex 2.2](https://huggingface.co/apus-ailab/APUS_Reflex2.2), [Piccolo-27B](https://huggingface.co/agentscope-ai/Piccolo-27B), [oenogarum](https://huggingface.co/plantwaterer/oenogarum), [munku](https://huggingface.co/plantwaterer/munku), [PKU-KCL-Meteor](https://docs.flide.org/models/meteor/), [Stealth Sheep](https://docs.flide.org/models/stealth_sheep/) and faster [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) live streams in Flide 0.2.5, up to 8.5 times as fast as their releases.

<details><summary>Earlier news</summary>

- 🧩 **2026-12-10** We added [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d), [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304), [Sieve-31B-v4](https://huggingface.co/sthanika-ai/Sieve-31B-v4) and [Sieve-9B-v3](https://huggingface.co/sthanika-ai/Sieve-9B-v3) in Flide 0.2.4, up to 9.4 times as fast as their releases, and [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), up to 7.4 times as fast as vLLM.
- 🧩 **2026-12-07** We added [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) and FunAudioLLM's [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) in Flide 0.2.3, up to 7.2 and 5.5 times as fast as vLLM.
- 🎧 **2026-12-01** We added audio in Flide 0.2.2 with LiquidAI's [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) and [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M), and the [Jeff](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae) models.
- 🍎 **2026-11-29** We added [Macs with Apple silicon](https://docs.flide.org/install/#macs) in Flide 0.2.1, through MLX.
- 🚀 **2026-11-27** We added AMD Instinct GPUs in Flide 0.2.0, where Flide answers up to 6.9 times as fast as vLLM on one MI210.
- 💬 **2026-11-26** We added [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) and [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) chat models, [kev-0.5b](https://huggingface.co/jaredpalmer/kev-0.5b), [kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b), [Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) and the text side of [clef-omni](https://huggingface.co/Cloudflare/clef-omni) in Flide 0.1.22, and `--quantize int8` for dense Qwen3.5.
- 🧩 **2026-11-24** We added [kudhab](https://huggingface.co/plantwaterer/kudhab), [joey-1](https://huggingface.co/baselabs/joey-1), [KnowLine-4B-Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5) and the small [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) models, and request limits for `flide serve` in Flide 0.1.21.
- 🤖 **2026-11-23** We added Gemma 4 agent sessions in Flide 0.1.20.
- 🐳 **2026-11-22** We added [Copernicus-31B](https://huggingface.co/Poindexter-Labs/Copernicus-31B), [liquamen](https://huggingface.co/plantwaterer/liquamen), [Logits-Sigma-1](https://huggingface.co/logitshq/Logits-Sigma-1) and [turion-jev-31b](https://huggingface.co/turion-ai/turion-jev-31b) in Flide 0.1.19, [d1-2B](https://huggingface.co/LiquidAI/d1-2B) now reads images, and Flide comes as a [Docker image](https://hub.docker.com/r/omnijev/flide).
- 💾 **2026-11-21** We added [cerno-27b-v1.1](https://huggingface.co/apertixai/cerno-27b-v1.1), [KnowLine-31B-Gen2](https://huggingface.co/PelaAI/KnowLine-31B-Gen2) and [Jeffan-27B-1211](https://huggingface.co/tattrongvu/Jeffan-27B-1211) in Flide 0.1.18, and an optional session cache.
- 🧩 **2026-11-20** We added [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) in Flide 0.1.17, and tensor parallel now needs less memory on each GPU.
- 🧩 **2026-11-13** We added three decision model families in Flide 0.1.16, including [d3](https://huggingface.co/vllm-sr/d3-turbo), [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) and [this-that](https://huggingface.co/flock-io/this-that-model-1.0), and also [d1-2B](https://huggingface.co/LiquidAI/d1-2B) from LiquidAI.
- 🪶 **2026-11-12** We added [d1-3B](https://huggingface.co/LiquidAI/d1-3B) from LiquidAI in Flide 0.1.15, and Gemma 4 now runs in FP8 with `--quantize fp8`, so Gemma 4 12B fits one 24 GB card.
- 🖼️ **2026-11-12** We added [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B) and [GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B) in Flide 0.1.14, and GLiDE-27B also reads images.
- ⚡ **2026-11-11** We added [FlexDM-LoRA-v2.1](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1), [Sieve-31B-v3](https://huggingface.co/sthanika-ai/Sieve-31B-v3) and [JDI-Decision-V1](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) in Flide 0.1.13, and precompiled kernels for RTX 40 series GPUs.
- ⚡ **2026-11-10** We added [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b), [Nimble-v4-max](https://huggingface.co/bespokelabs/Nimble-v4-max) and [clef-flash](https://huggingface.co/Cloudflare/clef-flash) in Flide 0.1.12, and precompiled kernels for RTX 50 series and RTX PRO 6000 GPUs.
- 📬 **2026-11-10** We added an [email triage demo](https://github.com/OmniJev/Flide/tree/main/examples) in Flide 0.1.11, where Flide tags 10,000 emails with eight questions each in 28 seconds on one H200.
- 🖼️ **2026-11-09** We added [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0), [Darwin-27B-RSI-Decision](https://huggingface.co/FINAL-Bench/Darwin-27B-RSI-Decision) and [KnowLine-31B-Gen1.5](https://huggingface.co/PelaAI/KnowLine-31B-Gen1.5) in Flide 0.1.10, and the KnowLine family now reads images.
- 🔌 **2026-11-09** We added [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) and [AutoTrust-Decider-Pro-35B](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-35B) in Flide 0.1.9, and `/v1/systemone` now takes several requests in one body.
- 🧩 **2026-11-08** We added two decision model families in Flide 0.1.8, including [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) and [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6), and also [drex-max-v1](https://huggingface.co/nace-ai/drex-max-v1).
- 📄 **2026-11-02** We released our paper [Flide: Accelerating Decision Inference with Exact State Forking](https://arxiv.org/abs/2610.42148) on arXiv.
- 🧩 **2026-10-29** We added three decision model families in Flide 0.1.7, including [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b), [Wald](https://huggingface.co/collections/org2ai/wald) and [Xor](https://huggingface.co/juspay/Xor-26B-A4B), and Gemma 4 mixture-of-experts models such as [KnowLine-26B-A4B](https://huggingface.co/PelaAI/KnowLine-26B-A4B-Gen2.5).
- ✅ **2026-10-29** We added two decision model families in Flide 0.1.6, including [Drex](https://huggingface.co/nace-ai/drex-v2.0) and [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5), and `flide verify` checks exact forking on your own model and requests.
- 🧩 **2026-10-28** We added six decision model families in Flide 0.1.5, including [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a), [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6), [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd), [Lychee](https://huggingface.co/LycheeAI/Lychee-27B), [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) and [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82), and images for [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) and [mammoth](https://huggingface.co/baselabs/mammoth-1).
- 🧩 **2026-10-26** We added five decision model families in Flide 0.1.4, including [cerno](https://huggingface.co/apertixai/cerno-27b), [JADE](https://huggingface.co/theunnecessarythings/JADE), [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8), [mammoth](https://huggingface.co/baselabs/mammoth-1) and [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586), and also [Quyet-1.0-Large](https://huggingface.co/chinhnc/Quyet-1.0-Large).
- 🧩 **2026-10-26** We added eight decision model families in Flide 0.1.3, including [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7), [Bespoke-Nimble](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3), [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8), [jiwo](https://huggingface.co/eljiwo/jiwo-4b), [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6), [mogan](https://huggingface.co/moganai/mogan-decision-31B-it), [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) and [Senova](https://huggingface.co/WangSenQWQ/Senova-4B), and LoRA adapters now serve as they are.
- 🧩 **2026-10-25** We added two decision model families in Flide 0.1.2, including [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) and [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b), and a question now takes up to 256 options.
- 🎉 **2026-10-24** We released Flide 0.1.0 on [PyPI](https://pypi.org/project/flide/), serving [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) and [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) chat models and the [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) and [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) decision models. Welcome to have a try.

</details>

## Quick start

Flide runs on an NVIDIA GPU under Linux or Windows WSL2, on an AMD Instinct GPU under Linux, and on a Mac with Apple silicon. Install it with uv, or pull the Docker image.

```bash
uv pip install flide
```

```bash
docker pull omnijev/flide
```

See the [docs](https://docs.flide.org) for every model, images, the API and all options. On an AMD GPU, install the ROCm build of PyTorch first, as [AMD GPUs](https://docs.flide.org/install/#amd-gpus) shows. On a Mac, Flide runs Qwen3.5 dense models, the decision models built on them, d1-2B, d1-3B and d1-Omni-2B on text, and Qwen-Audio-3.1-Jev-Tiny on audio, as [Macs](https://docs.flide.org/install/#macs) shows.

## Example

Flide answers eight questions for each of 10,000 emails in only 28 s. The [email triage demo](https://github.com/OmniJev/Flide/tree/main/examples) has the code to run it yourself.

<p align="center">
  <img alt="An email and its eight answers, all from one forward pass" src="examples/answers.gif" width="100%">
</p>

<p align="center">
  <img alt="Time for one email and for 10,000 emails, Flide against three other engines" src="examples/chart.png" width="100%">
</p>

On one H200 with OneJev1.6-0.8B, Flide answers one email in 10.0 ms and all 10,000 in 28 seconds, 3.5 times as fast as the fastest other engine for one email and 4.1 times for all of them.

## Models

The last three columns say how much faster Flide answers one request than the engine its release ships, as the median latency over the requests of each workload on one H200, where DI is the Decision Index. The chat models and Nemotron Decision run against the faster of vLLM and SGLang (Qwen2.5 against SGLang, as vLLM refuses it, and Qwen4 against vLLM), and OneJev against qev, the engine it used before Flide. KnowLine 4B, KnowLine 35B and Turion run with `--quantize fp8`, as their releases serve them in FP8. T-Decision's are its FP8 checkpoints, and cerno v1 was timed on an A40, so its page gives its speed. GLiDE, Nimble-v4-max and d1's typed questions come with `uv pip install flide-contrib`. A value marked ~ is the average over the sizes tested. Qwen-Audio-Jev takes audio only, and on its official test sets and FLEURS Flide answers it 3.8 to 5.5 times as fast as its vLLM backend. Vela 3 finds spans, and on such questions Flide is 2.2 to 10.3 times faster than its release. Fish ATD takes live audio, and one H200 keeps about 88 of its streams in real time, its release about 5.

| Model | Inputs | DI | MultiRC | QuALITY |
|---|---|---:|---:|---:|
| [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0) | text | 1.4× | 1.3× | 1.3× |
| [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7) | text | 3.7× | 9.3× | 2.6× |
| [APUS Reflex](https://huggingface.co/apus-ailab/APUS_Reflex2.2) | text | 1.2× | 2.5× | 1.1× |
| [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) | text, images | ~3.2× | ~7.6× | ~1.6× |
| [Bespoke-Nimble](https://huggingface.co/bespokelabs/Nimble-v4-max) | text | ~2.1× | ~1.8× | ~1.5× |
| [cerno](https://huggingface.co/apertixai/cerno-27b) | text | ~3.3× | ~8.1× | ~1.1× |
| [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304) | text, images | | | |
| [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6) | text, images | ~1.8× | ~1.3× | ~1.2× |
| [Copernicus](https://huggingface.co/Poindexter-Labs/Copernicus-31B) | text | 1.4× | 2.0× | 1.4× |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B), [d1-3B](https://huggingface.co/LiquidAI/d1-3B), [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | text, images, audio | ~1.8× | ~1.3× | ~1.2× |
| [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) | text, images | ~4.5× | ~2.2× | ~1.7× |
| [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8) | text | ~1.4× | ~4.2× | ~1.2× |
| [Decision 2.0](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) | text | 4.5× | 5.9× | 2.8× |
| [Drex](https://huggingface.co/nace-ai/drex-v2.0) | text, images | ~2.8× | ~6.2× | ~1.5× |
| [Fish ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) | live audio | | | |
| [FlexDM](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1) | text | ~1.2× | ~1.6× | ~1.9× |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) | text, images | ~1.3× | ~1.7× | ~1.0× |
| [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b) | text, images | ~4.1× | ~1.6× | ~1.6× |
| [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) | text, images | 4.4× | | 1.5× |
| [JADE](https://huggingface.co/theunnecessarythings/JADE) | text | 2.0× | 9.2× | 1.7× |
| [JDI-Decision](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) | text, images | 1.3× | 2.8× | 1.3× |
| [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae), [Jeff 1.0](https://huggingface.co/collections/jgeuter/jeff-10-6aca9c156b97a2fd63a73422) | text | ~2.1× | ~3.0× | ~1.6× |
| [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a) | text | ~2.1× | ~2.1× | ~1.5× |
| [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6) | text, images | 1.5× | 5.8× | 1.2× |
| [jiwo](https://huggingface.co/eljiwo/jiwo-4b) | text | ~1.9× | ~5.9× | ~1.8× |
| [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) | text | 1.0× | 1.2× | 1.1× |
| [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd) | text | ~5.2× | ~1.4× | ~1.7× |
| [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5) | text, images | ~1.5× | ~4.3× | ~1.4× |
| [kudhab](https://huggingface.co/plantwaterer/kudhab) | text | 1.1× | 1.2× | 1.1× |
| [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8) | text | 2.3× | 8.6× | 1.2× |
| [liquamen](https://huggingface.co/plantwaterer/liquamen) | text | ~1.7× | ~1.9× | ~1.7× |
| [Logits Sigma](https://huggingface.co/logitshq/Logits-Sigma-1) | text | 1.1× | 1.4× | 1.0× |
| [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) | text, images | 1.7× | 7.1× | 1.2× |
| [Lychee](https://huggingface.co/LycheeAI/Lychee-27B) | text | 1.4× | 1.5× | 1.4× |
| [mammoth](https://huggingface.co/baselabs/mammoth-1) | text, images | ~5.4× | ~4.2× | ~2.7× |
| [mogan](https://huggingface.co/moganai/mogan-decision-31B-it) | text | 1.6× | 8.5× | 1.8× |
| [munku](https://huggingface.co/plantwaterer/munku) | text | 1.8× | 1.9× | 1.7× |
| [Nemotron Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | text | 1.1× | 1.0× | 1.0× |
| [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) | text, images, video | ~6.8× | 7.3× | 4.7× |
| [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) | text | 4.2× | 5.0× | ~1.5× |
| [PKU-KCL-Meteor-v1.5-0.8B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-0.8B), [PKU-KCL-Meteor-v1.5-2B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B) | text | ~5.5× | ~1.8× | ~1.8× |
| [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | text, images | ~2.2× | ~1.4× | ~1.3× |
| [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) | text | ~3.9× | ~7.1× | ~1.6× |
| [Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev), [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | audio | | | |
| [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) and [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | text | ~1.5× | ~4.4× | ~1.2× |
| [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) | text, images | ~2.1× | ~4.8× | ~1.3× |
| [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) | text | ~1.4× | ~7.3× | ~1.1× |
| [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) | text | 5.7× | 3.8× | 2.7× |
| [Senova](https://huggingface.co/WangSenQWQ/Senova-4B) | text | 3.1× | 28.1× | 1.2× |
| [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586) | text | ~2.1× | ~6.0× | ~2.2× |
| [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82) | text | 2.6× | 1.1× | 1.2× |
| [stealth-sheep-2b-release](https://huggingface.co/yabel/stealth-sheep-2b-release) | text, images | 4.7× | 2.3× | 1.7× |
| [Strands Decider](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | text, images | ~3.3× | ~2.4× | ~1.9× |
| [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b) | text | 3.3× | 11.9× | 3.0× |
| [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d) | text, images | ~6.2× | ~4.2× | ~2.5× |
| [this-that](https://huggingface.co/flock-io/this-that-model-1.0) | text | 4.3× | 1.5× | 2.0× |
| [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | text, images | 1.6× | 8.4× | 1.5× |
| [Turion](https://huggingface.co/turion-ai/turion-jev-31b) | text | 1.1× | 1.1× | 1.0× |
| [vela3-flash](https://huggingface.co/vllm-sr/vela3-flash), [vela3-mini](https://huggingface.co/vllm-sr/vela3-mini), [vela3-lite](https://huggingface.co/vllm-sr/vela3-lite) | text, images |  |  |  |
| [Wald](https://huggingface.co/collections/org2ai/wald) | text | 1.6× | 12.7× | 1.5× |
| [Xor](https://huggingface.co/juspay/Xor-26B-A4B) | text, images, video | 2.5× | 6.2× | 2.8× |

## Options

| Option | What it does |
|---|---|
| `--session-cache-gb 40` | keeps the states of earlier requests, so an agent's next step reads only what is new, and computes a start that several requests share once |
| `--batch-invariant` | the same bits for a request whatever it is batched with, at some cost in speed |
| `--quantize fp8` | Qwen2.5, Qwen3, Qwen3.5 and Gemma 4 in FP8 on NVIDIA Ada, Hopper and Blackwell GPUs |
| `--quantize int8` | Qwen2.5, Qwen3, Qwen3.5 and Gemma 4 in int8 on NVIDIA Ampere and later GPUs and on AMD Instinct GPUs, with `--batch-invariant` the same bits at any load |
| `--frontends 2` | HTTP, rendering and tokenizing in two processes of their own, for many clients |

## 💬 Community

| Where | What it is for |
| --- | --- |
| <a href="https://www.reddit.com/r/FlideCommunity/"><img alt="Reddit" src="https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white"></a> | Ask questions, post speed numbers from your GPU and show what you built with Flide |
| <a href="https://github.com/OmniJev/Flide/issues"><img alt="Issues" src="https://img.shields.io/badge/GitHub-Issues-24292F?style=flat-square&logo=github&logoColor=white"></a> | Report bugs and request features |
| <a href="https://github.com/OmniJev/Flide/pulls"><img alt="Pull requests" src="https://img.shields.io/badge/GitHub-Pull_requests-8250DF?style=flat-square&logo=github&logoColor=white"></a> | Send new models, kernels and fixes. PRs welcome. |
| <a href="https://docs.flide.org"><img alt="Docs" src="https://img.shields.io/badge/Docs-docs.flide.org-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white"></a> | Every model, the API and all options |

## License

Apache-2.0. `flide/kernels/fla` holds the Gated DeltaNet kernels of
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT), and `flide/kernels/gdn.py` a
kernel derived from two of them; THIRD_PARTY_NOTICES lists them with the other code Flide builds on.

## Citation

If you use Flide in your research, please cite our [paper](https://arxiv.org/abs/2610.42148).

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
