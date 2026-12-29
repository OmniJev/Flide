<p align="center">
  <img alt="Flide：以精确的状态分叉实现极速决策推理" src="zh/banner.svg" width="100%">
</p>

<p align="center"><a href="../../README.md">English</a> · <b>简体中文</b> · <a href="README_ja.md">日本語</a> · <a href="README_ko.md">한국어</a></p>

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
  <a href="../../LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-EF476F?style=flat-square&logo=apache&logoColor=white"></a>
</p>

<p align="center"><a href="#-动态">动态</a> · <a href="#快速开始">快速开始</a> · <a href="#模型">模型</a> · <a href="#选项">选项</a> · <a href="#-社区">社区</a></p>

[Flide](https://docs.flide.org) 是面向 Jev 类决策模型的高速推理基础设施。凭借精确状态分叉，它比 vLLM 和 SGLang 最高快 9.5 倍，每个答案都和模型单独回答这道题时完全一致。接口是 Jev 的 `/v1/systemone`。

<p align="center">
  <img alt="比 vLLM 和 SGLang 快 9.5 倍；精确的状态分叉；极速" src="zh/highlights.svg" width="100%">
</p>

<p align="center">
  <img alt="一个状态分叉给三个问题，一次前向传播给出每个问题的答案" src="zh/answers.svg" width="100%">
</p>


## 🔥 动态

- 🧩 **2026-12-28** Flide 0.2.6.post1 新增 Fish Audio 的实时说话结束检测模型 [Fish ATD](https://docs.flide.org/models/fish_atd/)（32 路同时跑时比它的发布版快 19 倍）。
- 🧩 **2026-12-24** Flide 0.2.6 新增信息抽取模型 [Vela 3](https://docs.flide.org/models/vela3/)（最高比它的发布版快 10.3 倍）和 NVIDIA 的 [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)。
- ⚡ **2026-12-18** Flide 0.2.5 新增 [d3 v3.1](https://huggingface.co/vllm-sr/d3)、[APUS Reflex 2.2](https://huggingface.co/apus-ailab/APUS_Reflex2.2)、[Piccolo-27B](https://huggingface.co/agentscope-ai/Piccolo-27B)、[oenogarum](https://huggingface.co/plantwaterer/oenogarum)、[munku](https://huggingface.co/plantwaterer/munku)、[PKU-KCL-Meteor](https://docs.flide.org/models/meteor/)、[Stealth Sheep](https://docs.flide.org/models/stealth_sheep/) 和更快的 [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) 实时流，最高比它们的发布版快 8.5 倍。

<details><summary>更早的动态</summary>

- 🧩 **2026-12-10** Flide 0.2.4 新增 [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d)、[cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304)、[Sieve-31B-v4](https://huggingface.co/sthanika-ai/Sieve-31B-v4) 和 [Sieve-9B-v3](https://huggingface.co/sthanika-ai/Sieve-9B-v3)，最高比它们的发布版快 9.4 倍；[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 最高比 vLLM 快 7.4 倍。
- 🧩 **2026-12-07** Flide 0.2.3 新增 [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) 和 FunAudioLLM 的 [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/)，最高分别比 vLLM 快 7.2 倍和 5.5 倍。
- 🎧 **2026-12-01** Flide 0.2.2 支持音频，新增 LiquidAI 的 [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) 和 [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M)，以及 [Jeff](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae) 模型。
- 🍎 **2026-11-29** Flide 0.2.1 支持 Apple 芯片的 [Mac](https://docs.flide.org/install/#macs)（通过 MLX）。
- 🚀 **2026-11-27** Flide 0.2.0 支持 AMD Instinct 显卡，在一张 MI210 上最高比 vLLM 快 6.9 倍。
- 💬 **2026-11-26** Flide 0.1.22 新增 [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) 和 [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) 聊天模型、[kev-0.5b](https://huggingface.co/jaredpalmer/kev-0.5b)、[kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b)、[Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) 和 [clef-omni](https://huggingface.co/Cloudflare/clef-omni) 的文字部分，以及稠密 Qwen3.5 的 `--quantize int8`。
- 🧩 **2026-11-24** Flide 0.1.21 新增 [kudhab](https://huggingface.co/plantwaterer/kudhab)、[joey-1](https://huggingface.co/baselabs/joey-1)、[KnowLine-4B-Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5) 和小尺寸的 [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) 模型，以及 `flide serve` 的请求上限。
- 🤖 **2026-11-23** Flide 0.1.20 新增 Gemma 4 的 agent 会话。
- 🐳 **2026-11-22** Flide 0.1.19 新增 [Copernicus-31B](https://huggingface.co/Poindexter-Labs/Copernicus-31B)、[liquamen](https://huggingface.co/plantwaterer/liquamen)、[Logits-Sigma-1](https://huggingface.co/logitshq/Logits-Sigma-1) 和 [turion-jev-31b](https://huggingface.co/turion-ai/turion-jev-31b)，[d1-2B](https://huggingface.co/LiquidAI/d1-2B) 能读图片了，并提供 [Docker 镜像](https://hub.docker.com/r/omnijev/flide)。
- 💾 **2026-11-21** Flide 0.1.18 新增 [cerno-27b-v1.1](https://huggingface.co/apertixai/cerno-27b-v1.1)、[KnowLine-31B-Gen2](https://huggingface.co/PelaAI/KnowLine-31B-Gen2) 和 [Jeffan-27B-1211](https://huggingface.co/tattrongvu/Jeffan-27B-1211)，并加了可选的 session cache。
- 🧩 **2026-11-20** Flide 0.1.17 新增 [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B)，张量并行更省显存。
- 🧩 **2026-11-13** Flide 0.1.16 新增三个决策模型家族，包括 [d3](https://huggingface.co/vllm-sr/d3-turbo)、[karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) 和 [this-that](https://huggingface.co/flock-io/this-that-model-1.0)，并支持 LiquidAI 的 [d1-2B](https://huggingface.co/LiquidAI/d1-2B)。
- 🪶 **2026-11-12** Flide 0.1.15 新增 LiquidAI 的 [d1-3B](https://huggingface.co/LiquidAI/d1-3B)，Gemma 4 也能用 `--quantize fp8` 跑 FP8 了，Gemma 4 12B 一张 24 GB 的卡就放得下。
- 🖼️ **2026-11-12** Flide 0.1.14 新增 [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B) 和 [GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B)，GLiDE-27B 还能读图片。
- ⚡ **2026-11-11** Flide 0.1.13 新增 [FlexDM-LoRA-v2.1](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1)、[Sieve-31B-v3](https://huggingface.co/sthanika-ai/Sieve-31B-v3) 和 [JDI-Decision-V1](https://huggingface.co/JoyIndustrial/JDI-Decision-V1)，并为 RTX 40 系显卡提供预编译内核。
- ⚡ **2026-11-10** Flide 0.1.12 新增 [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b)、[Nimble-v4-max](https://huggingface.co/bespokelabs/Nimble-v4-max) 和 [clef-flash](https://huggingface.co/Cloudflare/clef-flash)，并为 RTX 50 系和 RTX PRO 6000 显卡提供预编译内核。
- 📬 **2026-11-10** Flide 0.1.11 新增[邮件分拣示例](https://github.com/OmniJev/Flide/tree/main/examples)，在一张 H200 上 28 秒给 1 万封邮件各回答 8 个问题。
- 🖼️ **2026-11-09** Flide 0.1.10 支持 [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0)、[Darwin-27B-RSI-Decision](https://huggingface.co/FINAL-Bench/Darwin-27B-RSI-Decision) 和 [KnowLine-31B-Gen1.5](https://huggingface.co/PelaAI/KnowLine-31B-Gen1.5)，KnowLine 系列也能读图片了。
- 🔌 **2026-11-09** Flide 0.1.9 支持 [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b) 和 [AutoTrust-Decider-Pro-35B](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-35B)，`/v1/systemone` 也能在一个请求体里接收多个请求。
- 🧩 **2026-11-08** Flide 0.1.8 新增两个决策模型家族，包括 [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) 和 [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6)，并支持 [drex-max-v1](https://huggingface.co/nace-ai/drex-max-v1)。
- 📄 **2026-11-02** 我们的论文 [Flide: Accelerating Decision Inference with Exact State Forking](https://arxiv.org/abs/2610.42148) 已发布到 arXiv。
- 🧩 **2026-10-29** Flide 0.1.7 新增三个决策模型家族，包括 [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b)、[Wald](https://huggingface.co/collections/org2ai/wald) 和 [Xor](https://huggingface.co/juspay/Xor-26B-A4B)，并支持 Gemma 4 混合专家模型，比如 [KnowLine-26B-A4B](https://huggingface.co/PelaAI/KnowLine-26B-A4B-Gen2.5)。
- ✅ **2026-10-29** Flide 0.1.6 新增两个决策模型家族，包括 [Drex](https://huggingface.co/nace-ai/drex-v2.0) 和 [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5)，新的 `flide verify` 可以在你自己的模型和请求上检查精确分叉。
- 🧩 **2026-10-28** Flide 0.1.5 新增六个决策模型家族，包括 [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a)、[JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6)、[Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd)、[Lychee](https://huggingface.co/LycheeAI/Lychee-27B)、[pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) 和 [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82)，[Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) 和 [mammoth](https://huggingface.co/baselabs/mammoth-1) 也能读图片了。
- 🧩 **2026-10-26** Flide 0.1.4 新增五个决策模型家族，包括 [cerno](https://huggingface.co/apertixai/cerno-27b)、[JADE](https://huggingface.co/theunnecessarythings/JADE)、[Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8)、[mammoth](https://huggingface.co/baselabs/mammoth-1) 和 [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586)，并支持 [Quyet-1.0-Large](https://huggingface.co/chinhnc/Quyet-1.0-Large)。
- 🧩 **2026-10-26** Flide 0.1.3 新增八个决策模型家族，包括 [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7)、[Bespoke-Nimble](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3)、[Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8)、[jiwo](https://huggingface.co/eljiwo/jiwo-4b)、[Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6)、[mogan](https://huggingface.co/moganai/mogan-decision-31B-it)、[Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) 和 [Senova](https://huggingface.co/WangSenQWQ/Senova-4B)，LoRA 适配器也能直接服务。
- 🧩 **2026-10-25** Flide 0.1.2 新增两个决策模型家族，包括 [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) 和 [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b)，每道题最多支持 256 个选项。
- 🎉 **2026-10-24** Flide 0.1.0 已发布到 [PyPI](https://pypi.org/project/flide/)，支持 [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) 和 [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) 对话模型，以及 [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) 和 [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) 决策模型，欢迎试用。

</details>

## 快速开始

Flide 在 Linux 或 Windows 的 WSL2 上用 NVIDIA 显卡运行，在 Linux 上用 AMD Instinct 显卡运行，也能在 Apple 芯片的 Mac 上运行。用 uv 安装，或者拉取 Docker 镜像。

```bash
uv pip install flide
```

```bash
docker pull omnijev/flide
```

每个模型的用法、图片、接口和全部选项见[文档](https://docs.flide.org)。用 AMD 显卡时先装 ROCm 版的 PyTorch，做法见 [AMD GPUs](https://docs.flide.org/install/#amd-gpus)。在 Mac 上，Flide 运行 Qwen3.5 稠密模型、基于它们的决策模型、d1-2B、d1-3B 和 d1-Omni-2B（文本），以及 Qwen-Audio-3.1-Jev-Tiny（音频），详见 [Macs](https://docs.flide.org/install/#macs)。

## 示例

Flide 给 1 万封邮件各回答 8 个问题，只花费28s。[邮件分拣示例](https://github.com/OmniJev/Flide/tree/main/examples)里有自己复现的代码。

<p align="center">
  <img alt="一封邮件和它的 8 个答案，都来自一次前向计算" src="../../examples/answers.gif" width="100%">
</p>

<p align="center">
  <img alt="回答一封邮件和 1 万封邮件的用时，Flide 对比另外三个引擎" src="../../examples/chart.png" width="100%">
</p>

在一张 H200 上用 OneJev1.6-0.8B，Flide 回答一封邮件要 10.0 毫秒，1 万封要 28 秒，比其他引擎里最快的分别快 3.5 倍和 4.1 倍。

## 模型

后三列是 Flide 回答单个请求比该模型发布版自带的引擎快多少倍，取每个数据集上请求的中位延迟，在一张 H200 上测，DI 指 Decision Index。聊天模型和 Nemotron Decision 对比的是 vLLM 和 SGLang 中更快的那个（vLLM 不接 Qwen2.5，它只和 SGLang 比；Qwen4 只和 vLLM 比），OneJev 对比的是它换用 Flide 之前的 qev，KnowLine 4B、KnowLine 35B 与 Turion 和各自的发布版一样用 FP8 跑（`--quantize fp8`）。T-Decision 测的是它的 FP8 检查点；cerno v1 是在 A40 上测的，速度见它的文档页。GLiDE、Nimble-v4-max 和 d1 的类型化问题要另装 `uv pip install flide-contrib`。带 ~ 的是测过的几个尺寸的平均值。Qwen-Audio-Jev 只收音频，在它的官方测试集和 FLEURS 上，Flide 比它的 vLLM 后端快 3.8 到 5.5 倍。Vela 3 做的是抽取，在这类问题上 Flide 比它的发布版快 2.2 到 10.3 倍。Fish ATD 收的是实时音频，一张 H200 能实时撑住它的大约 88 路，它的发布版大约 5 路。

| 模型 | 输入 | DI | MultiRC | QuALITY |
|---|---|---:|---:|---:|
| [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0) | 文本 | 1.4× | 1.3× | 1.3× |
| [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7) | 文本 | 3.7× | 9.3× | 2.6× |
| [APUS Reflex](https://huggingface.co/apus-ailab/APUS_Reflex2.2) | 文本 | 1.2× | 2.5× | 1.1× |
| [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) | 文本、图片 | ~3.2× | ~7.6× | ~1.6× |
| [Bespoke-Nimble](https://huggingface.co/bespokelabs/Nimble-v4-max) | 文本 | ~2.1× | ~1.8× | ~1.5× |
| [cerno](https://huggingface.co/apertixai/cerno-27b) | 文本 | ~3.3× | ~8.1× | ~1.1× |
| [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304) | 文本、图片 | | | |
| [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6) | 文本、图片 | ~1.8× | ~1.3× | ~1.2× |
| [Copernicus](https://huggingface.co/Poindexter-Labs/Copernicus-31B) | 文本 | 1.4× | 2.0× | 1.4× |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B), [d1-3B](https://huggingface.co/LiquidAI/d1-3B), [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | 文本、图片、音频 | ~1.8× | ~1.3× | ~1.2× |
| [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) | 文本、图片 | ~4.5× | ~2.2× | ~1.7× |
| [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8) | 文本 | ~1.4× | ~4.2× | ~1.2× |
| [Decision 2.0](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) | 文本 | 4.5× | 5.9× | 2.8× |
| [Drex](https://huggingface.co/nace-ai/drex-v2.0) | 文本、图片 | ~2.8× | ~6.2× | ~1.5× |
| [Fish ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) | 实时音频 | | | |
| [FlexDM](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1) | 文本 | ~1.2× | ~1.6× | ~1.9× |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) | 文本、图片 | ~1.3× | ~1.7× | ~1.0× |
| [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b) | 文本、图片 | ~4.1× | ~1.6× | ~1.6× |
| [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) | 文本、图片 | 4.4× | | 1.5× |
| [JADE](https://huggingface.co/theunnecessarythings/JADE) | 文本 | 2.0× | 9.2× | 1.7× |
| [JDI-Decision](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) | 文本、图像 | 1.3× | 2.8× | 1.3× |
| [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae), [Jeff 1.0](https://huggingface.co/collections/jgeuter/jeff-10-6aca9c156b97a2fd63a73422) | 文本 | ~2.1× | ~3.0× | ~1.6× |
| [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a) | 文本 | ~2.1× | ~2.1× | ~1.5× |
| [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6) | 文本、图片 | 1.5× | 5.8× | 1.2× |
| [jiwo](https://huggingface.co/eljiwo/jiwo-4b) | 文本 | ~1.9× | ~5.9× | ~1.8× |
| [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) | 文本 | 1.0× | 1.2× | 1.1× |
| [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd) | 文本 | ~5.2× | ~1.4× | ~1.7× |
| [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5) | 文本、图片 | ~1.5× | ~4.3× | ~1.4× |
| [kudhab](https://huggingface.co/plantwaterer/kudhab) | 文本 | 1.1× | 1.2× | 1.1× |
| [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8) | 文本 | 2.3× | 8.6× | 1.2× |
| [liquamen](https://huggingface.co/plantwaterer/liquamen) | 文本 | ~1.7× | ~1.9× | ~1.7× |
| [Logits Sigma](https://huggingface.co/logitshq/Logits-Sigma-1) | 文本 | 1.1× | 1.4× | 1.0× |
| [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) | 文本、图片 | 1.7× | 7.1× | 1.2× |
| [Lychee](https://huggingface.co/LycheeAI/Lychee-27B) | 文本 | 1.4× | 1.5× | 1.4× |
| [mammoth](https://huggingface.co/baselabs/mammoth-1) | 文本、图片 | ~5.4× | ~4.2× | ~2.7× |
| [mogan](https://huggingface.co/moganai/mogan-decision-31B-it) | 文本 | 1.6× | 8.5× | 1.8× |
| [munku](https://huggingface.co/plantwaterer/munku) | 文本 | 1.8× | 1.9× | 1.7× |
| [Nemotron Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | 文本 | 1.1× | 1.0× | 1.0× |
| [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) | 文本、图片、视频 | ~6.8× | 7.3× | 4.7× |
| [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) | 文本 | 4.2× | 5.0× | ~1.5× |
| [PKU-KCL-Meteor-v1.5-0.8B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-0.8B), [PKU-KCL-Meteor-v1.5-2B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B) | 文本 | ~5.5× | ~1.8× | ~1.8× |
| [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | 文本、图片 | ~2.2× | ~1.4× | ~1.3× |
| [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) | 文本 | ~3.9× | ~7.1× | ~1.6× |
| [Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev), [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | 音频 | | | |
| [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) 和 [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | 文本 | ~1.5× | ~4.4× | ~1.2× |
| [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) | 文本、图片 | ~2.1× | ~4.8× | ~1.3× |
| [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) | 文本 | ~1.4× | ~7.3× | ~1.1× |
| [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) | 文本 | 5.7× | 3.8× | 2.7× |
| [Senova](https://huggingface.co/WangSenQWQ/Senova-4B) | 文本 | 3.1× | 28.1× | 1.2× |
| [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586) | 文本 | ~2.1× | ~6.0× | ~2.2× |
| [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82) | 文本 | 2.6× | 1.1× | 1.2× |
| [stealth-sheep-2b-release](https://huggingface.co/yabel/stealth-sheep-2b-release) | 文本、图片 | 4.7× | 2.3× | 1.7× |
| [Strands Decider](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | 文本、图片 | ~3.3× | ~2.4× | ~1.9× |
| [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b) | 文本 | 3.3× | 11.9× | 3.0× |
| [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d) | 文本、图片 | ~6.2× | ~4.2× | ~2.5× |
| [this-that](https://huggingface.co/flock-io/this-that-model-1.0) | 文本 | 4.3× | 1.5× | 2.0× |
| [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | 文本、图片 | 1.6× | 8.4× | 1.5× |
| [Turion](https://huggingface.co/turion-ai/turion-jev-31b) | 文本 | 1.1× | 1.1× | 1.0× |
| [vela3-flash](https://huggingface.co/vllm-sr/vela3-flash), [vela3-mini](https://huggingface.co/vllm-sr/vela3-mini), [vela3-lite](https://huggingface.co/vllm-sr/vela3-lite) | 文本、图片 |  |  |  |
| [Wald](https://huggingface.co/collections/org2ai/wald) | 文本 | 1.6× | 12.7× | 1.5× |
| [Xor](https://huggingface.co/juspay/Xor-26B-A4B) | 文本、图片、视频 | 2.5× | 6.2× | 2.8× |

## 选项

| 选项 | 作用 |
|---|---|
| `--session-cache-gb 40` | 保存之前请求的状态，智能体的下一步只读新增的部分；多个请求开头相同时，开头只算一次 |
| `--batch-invariant` | 无论和哪些请求同批，同一个请求的结果逐位相同，速度略慢 |
| `--quantize fp8` | 在 NVIDIA Ada、Hopper、Blackwell 显卡上以 FP8 运行 Qwen2.5、Qwen3、Qwen3.5 和 Gemma 4 |
| `--quantize int8` | 在 NVIDIA Ampere 及更新的显卡和 AMD Instinct 显卡上以 int8 运行 Qwen2.5、Qwen3、Qwen3.5 和 Gemma 4，加上 `--batch-invariant` 后任何负载下结果都逐位相同 |
| `--frontends 2` | HTTP、渲染和分词放到两个独立进程里，适合大量客户端 |

## 💬 社区

| 渠道 | 用来做什么 |
| --- | --- |
| <a href="https://www.reddit.com/r/FlideCommunity/"><img alt="Reddit" src="https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white"></a> | 提问，晒你的 GPU 上测到的速度，展示你用 Flide 做的东西 |
| <a href="https://github.com/OmniJev/Flide/issues"><img alt="Issues" src="https://img.shields.io/badge/GitHub-Issues-24292F?style=flat-square&logo=github&logoColor=white"></a> | 报 bug，提功能需求 |
| <a href="https://github.com/OmniJev/Flide/pulls"><img alt="Pull requests" src="https://img.shields.io/badge/GitHub-Pull_requests-8250DF?style=flat-square&logo=github&logoColor=white"></a> | 提交新模型、内核和修复，欢迎 PR |
| <a href="https://docs.flide.org"><img alt="Docs" src="https://img.shields.io/badge/Docs-docs.flide.org-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white"></a> | 每个模型、API 和所有选项 |

## 许可证

Apache-2.0。`flide/kernels/fla` 收录了 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）的 Gated DeltaNet 内核，`flide/kernels/gdn.py` 中有一个内核改写自其中两个；THIRD_PARTY_NOTICES 列出了它们和 Flide 用到的其他代码。

## 引用

如果 Flide 对你的研究有帮助，请引用我们的[论文](https://arxiv.org/abs/2610.42148)。

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
