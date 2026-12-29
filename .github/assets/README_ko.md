<p align="center">
  <img alt="Flide: 정확한 상태 포킹으로 빠른 의사결정 추론" src="banner.svg" width="100%">
</p>

<p align="center"><a href="../../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <a href="README_ja.md">日本語</a> · <b>한국어</b></p>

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

<p align="center"><a href="#-뉴스">뉴스</a> · <a href="#빠른-시작">빠른 시작</a> · <a href="#모델">모델</a> · <a href="#옵션">옵션</a> · <a href="#-커뮤니티">커뮤니티</a></p>

[Flide](https://docs.flide.org)는 Jev 방식 의사결정 모델을 위한 빠른 추론 인프라입니다. 정확한 상태 포킹으로 vLLM과 SGLang보다 최대 9.5배 빠르며, 모든 답은 모델이 그 질문 하나만 받았을 때의 답과 같습니다. Jev `/v1/systemone` API를 제공합니다.

<p align="center">
  <img alt="vLLM과 SGLang보다 9.5배 빠름, 정확한 상태 포킹, 매우 빠름" src="highlights.svg" width="100%">
</p>

<p align="center">
  <img alt="하나의 상태를 세 질문으로 포킹하고, 각 질문은 한 번의 순전파로 답함" src="answers.svg" width="100%">
</p>


## 🔥 뉴스

- 🧩 **2026-12-28** Flide 0.2.6.post1에서 Fish Audio의 실시간 발화 종료 감지 모델 [Fish ATD](https://docs.flide.org/models/fish_atd/)(32개 스트림 동시 처리 시 릴리스보다 19배 빠름)를 추가했습니다.
- 🧩 **2026-12-24** Flide 0.2.6에서 정보 추출 모델 [Vela 3](https://docs.flide.org/models/vela3/)(릴리스보다 최대 10.3배 빠름)와 NVIDIA의 [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)을 지원합니다.
- ⚡ **2026-12-18** Flide 0.2.5에서 [d3 v3.1](https://huggingface.co/vllm-sr/d3), [APUS Reflex 2.2](https://huggingface.co/apus-ailab/APUS_Reflex2.2), [Piccolo-27B](https://huggingface.co/agentscope-ai/Piccolo-27B), [oenogarum](https://huggingface.co/plantwaterer/oenogarum), [munku](https://huggingface.co/plantwaterer/munku), [PKU-KCL-Meteor](https://docs.flide.org/models/meteor/), [Stealth Sheep](https://docs.flide.org/models/stealth_sheep/)와 더 빨라진 [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) 라이브 스트림을 지원해 각 릴리스보다 최대 8.5배 빠릅니다.

<details><summary>이전 뉴스</summary>

- 🧩 **2026-12-10** Flide 0.2.4에서 [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d), [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304), [Sieve-31B-v4](https://huggingface.co/sthanika-ai/Sieve-31B-v4), [Sieve-9B-v3](https://huggingface.co/sthanika-ai/Sieve-9B-v3)를 지원해 각 릴리스보다 최대 9.4배 빠르고, [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)는 vLLM보다 최대 7.4배 빠릅니다.
- 🧩 **2026-12-07** Flide 0.2.3에서 [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb)와 FunAudioLLM의 [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/)를 지원해 vLLM보다 각각 최대 7.2배, 5.5배 빠릅니다.
- 🎧 **2026-12-01** Flide 0.2.2에서 오디오를 지원해 LiquidAI의 [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B)와 [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M), 그리고 [Jeff](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae) 모델을 쓸 수 있습니다.
- 🍎 **2026-11-29** Flide 0.2.1에서 Apple 실리콘 [Mac](https://docs.flide.org/install/#macs)을 MLX로 지원합니다.
- 🚀 **2026-11-27** Flide 0.2.0에서 AMD Instinct GPU를 지원하며, MI210 한 장에서 vLLM보다 최대 6.9배 빠르게 답합니다.
- 💬 **2026-11-26** Flide 0.1.22에 [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e)와 [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) 채팅 모델, [kev-0.5b](https://huggingface.co/jaredpalmer/kev-0.5b), [kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b), [Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B), [clef-omni](https://huggingface.co/Cloudflare/clef-omni)의 텍스트 부분과 밀집 Qwen3.5의 `--quantize int8`를 추가했습니다.
- 🧩 **2026-11-24** Flide 0.1.21에 [kudhab](https://huggingface.co/plantwaterer/kudhab), [joey-1](https://huggingface.co/baselabs/joey-1), [KnowLine-4B-Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5), 작은 크기의 [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) 모델과 `flide serve` 요청 한도를 추가했습니다.
- 🤖 **2026-11-23** Flide 0.1.20에 Gemma 4 에이전트 세션을 추가했습니다.
- 🐳 **2026-11-22** Flide 0.1.19에 [Copernicus-31B](https://huggingface.co/Poindexter-Labs/Copernicus-31B), [liquamen](https://huggingface.co/plantwaterer/liquamen), [Logits-Sigma-1](https://huggingface.co/logitshq/Logits-Sigma-1), [turion-jev-31b](https://huggingface.co/turion-ai/turion-jev-31b)를 추가하고, [d1-2B](https://huggingface.co/LiquidAI/d1-2B)가 이미지를 읽을 수 있게 되었으며, [Docker 이미지](https://hub.docker.com/r/omnijev/flide)도 제공합니다.
- 💾 **2026-11-21** Flide 0.1.18에 [cerno-27b-v1.1](https://huggingface.co/apertixai/cerno-27b-v1.1), [KnowLine-31B-Gen2](https://huggingface.co/PelaAI/KnowLine-31B-Gen2), [Jeffan-27B-1211](https://huggingface.co/tattrongvu/Jeffan-27B-1211)를 추가하고, 선택적인 session cache를 넣었습니다.
- 🧩 **2026-11-20** Flide 0.1.17에 [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B)를 추가하고, 텐서 병렬의 GPU 메모리 사용량을 줄였습니다.
- 🧩 **2026-11-13** Flide 0.1.16에 [d3](https://huggingface.co/vllm-sr/d3-turbo), [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039), [this-that](https://huggingface.co/flock-io/this-that-model-1.0)를 포함한 세 의사결정 모델 계열과, LiquidAI의 [d1-2B](https://huggingface.co/LiquidAI/d1-2B)를 추가했습니다.
- 🪶 **2026-11-12** Flide 0.1.15에 LiquidAI의 [d1-3B](https://huggingface.co/LiquidAI/d1-3B)를 추가하고, Gemma 4도 `--quantize fp8`로 FP8로 실행되어 Gemma 4 12B가 24 GB 카드 한 장에 들어갑니다.
- 🖼️ **2026-11-12** Flide 0.1.14에 [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B), [GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B)를 추가하고, GLiDE-27B는 이미지도 읽습니다.
- ⚡ **2026-11-11** Flide 0.1.13에 [FlexDM-LoRA-v2.1](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1), [Sieve-31B-v3](https://huggingface.co/sthanika-ai/Sieve-31B-v3), [JDI-Decision-V1](https://huggingface.co/JoyIndustrial/JDI-Decision-V1)를 추가하고, RTX 40 시리즈 GPU용 사전 컴파일 커널을 넣었습니다.
- ⚡ **2026-11-10** Flide 0.1.12에 [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b), [Nimble-v4-max](https://huggingface.co/bespokelabs/Nimble-v4-max), [clef-flash](https://huggingface.co/Cloudflare/clef-flash)를 추가하고, RTX 50 시리즈와 RTX PRO 6000 GPU용 사전 컴파일 커널을 넣었습니다.
- 📬 **2026-11-10** Flide 0.1.11에 [이메일 분류 데모](https://github.com/OmniJev/Flide/tree/main/examples)를 추가했습니다. H200 한 장으로 이메일 10,000통에 각각 8개의 질문을 28초 만에 답합니다.
- 🖼️ **2026-11-09** Flide 0.1.10에 [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0), [Darwin-27B-RSI-Decision](https://huggingface.co/FINAL-Bench/Darwin-27B-RSI-Decision), [KnowLine-31B-Gen1.5](https://huggingface.co/PelaAI/KnowLine-31B-Gen1.5)를 추가했고, KnowLine 계열이 이제 이미지를 읽습니다.
- 🔌 **2026-11-09** Flide 0.1.9에 [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b)와 [AutoTrust-Decider-Pro-35B](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-35B)를 추가했고, `/v1/systemone`이 이제 하나의 본문에 여러 요청을 받습니다.
- 🧩 **2026-11-08** Flide 0.1.8에 [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98), [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6)를 포함한 두 의사결정 모델 계열과 [drex-max-v1](https://huggingface.co/nace-ai/drex-max-v1)를 추가했습니다.
- 📄 **2026-11-02** 논문 [Flide: Accelerating Decision Inference with Exact State Forking](https://arxiv.org/abs/2610.42148)을 arXiv에 공개했습니다.
- 🧩 **2026-10-29** Flide 0.1.7에 [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b), [Wald](https://huggingface.co/collections/org2ai/wald), [Xor](https://huggingface.co/juspay/Xor-26B-A4B)를 포함한 세 의사결정 모델 계열과, [KnowLine-26B-A4B](https://huggingface.co/PelaAI/KnowLine-26B-A4B-Gen2.5) 같은 Gemma 4 전문가 혼합 모델을 추가했습니다.
- ✅ **2026-10-29** Flide 0.1.6에 [Drex](https://huggingface.co/nace-ai/drex-v2.0), [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5)을 포함한 두 의사결정 모델 계열을 추가했고, `flide verify`로 직접 고른 모델과 요청에서 정확한 포킹을 확인할 수 있습니다.
- 🧩 **2026-10-28** Flide 0.1.5에 [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a), [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6), [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd), [Lychee](https://huggingface.co/LycheeAI/Lychee-27B), [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2), [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82)를 포함한 여섯 의사결정 모델 계열과, [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6), [mammoth](https://huggingface.co/baselabs/mammoth-1)의 이미지 입력을 추가했습니다.
- 🧩 **2026-10-26** Flide 0.1.4에 [cerno](https://huggingface.co/apertixai/cerno-27b), [JADE](https://huggingface.co/theunnecessarythings/JADE), [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8), [mammoth](https://huggingface.co/baselabs/mammoth-1), [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586)를 포함한 다섯 의사결정 모델 계열과 [Quyet-1.0-Large](https://huggingface.co/chinhnc/Quyet-1.0-Large)를 추가했습니다.
- 🧩 **2026-10-26** Flide 0.1.3에 [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7), [Bespoke-Nimble](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3), [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8), [jiwo](https://huggingface.co/eljiwo/jiwo-4b), [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6), [mogan](https://huggingface.co/moganai/mogan-decision-31B-it), [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6), [Senova](https://huggingface.co/WangSenQWQ/Senova-4B)을 포함한 여덟 의사결정 모델 계열을 추가했고, LoRA 어댑터를 그대로 서빙합니다.
- 🧩 **2026-10-25** Flide 0.1.2에 [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004), [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b)를 포함한 두 의사결정 모델 계열을 추가했고, 이제 한 질문에 선택지를 최대 256개까지 줄 수 있습니다.
- 🎉 **2026-10-24** Flide 0.1.0을 [PyPI](https://pypi.org/project/flide/)에 공개했습니다. [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f), [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) 채팅 모델과 [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d), [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) 의사결정 모델을 서빙합니다. 한번 사용해 보세요.

</details>

## 빠른 시작

Flide는 Linux 또는 Windows WSL2의 NVIDIA GPU, Linux의 AMD Instinct GPU, Apple 실리콘 Mac에서 실행됩니다. uv로 설치하거나 Docker 이미지를 받으세요.

```bash
uv pip install flide
```

```bash
docker pull omnijev/flide
```

모든 모델, 이미지, API, 전체 옵션은 [문서](https://docs.flide.org)를 참고하세요. AMD GPU에서는 ROCm용 PyTorch를 먼저 설치하세요. 방법은 [AMD GPUs](https://docs.flide.org/install/#amd-gpus)에 있습니다. Mac에서는 Qwen3.5 dense 모델, 이를 바탕으로 한 의사결정 모델, d1-2B, d1-3B, d1-Omni-2B(텍스트), Qwen-Audio-3.1-Jev-Tiny(오디오)가 실행됩니다. 자세한 내용은 [Macs](https://docs.flide.org/install/#macs)에 있습니다.

## 예시

Flide는 이메일 10,000통 각각의 질문 8개에 단 28초 만에 답합니다. [이메일 분류 데모](https://github.com/OmniJev/Flide/tree/main/examples)에 직접 실행해 볼 수 있는 코드가 있습니다.

<p align="center">
  <img alt="이메일 한 통과 답 8개, 모두 한 번의 순전파에서" src="../../examples/answers.gif" width="100%">
</p>

<p align="center">
  <img alt="이메일 한 통과 10,000통에 걸리는 시간, Flide와 다른 엔진 세 개" src="../../examples/chart.png" width="100%">
</p>

H200 한 장과 OneJev1.6-0.8B로 Flide는 이메일 한 통을 10.0 ms에, 10,000통 전체를 28초에 답합니다. 다른 엔진 중 가장 빠른 것보다 각각 3.5배, 4.1배 빠릅니다.

## 모델

마지막 세 열은 Flide가 각 모델의 릴리스에 포함된 엔진보다 한 요청에 몇 배 빨리 답하는지를 보여 줍니다. H200 한 장에서 각 워크로드 요청들의 중앙값 지연 시간으로 측정했으며, DI는 Decision Index입니다. 채팅 모델과 Nemotron Decision은 vLLM과 SGLang 중 더 빠른 쪽과(vLLM이 받지 않는 Qwen2.5는 SGLang과, Qwen4는 vLLM과), OneJev는 Flide 이전에 쓰던 엔진인 qev와 비교했습니다. KnowLine 4B, KnowLine 35B와 Turion은 릴리스가 FP8로 서빙하므로 `--quantize fp8`로 실행했습니다. T-Decision은 FP8 체크포인트로 측정했고, cerno v1은 A40에서 측정해 속도는 해당 문서 페이지에 있습니다. GLiDE, Nimble-v4-max와 d1의 타입 질문은 `uv pip install flide-contrib`로 설치합니다. ~가 붙은 값은 테스트한 크기들의 평균입니다. Qwen-Audio-Jev는 오디오만 받으며, 공식 테스트 세트와 FLEURS에서 Flide가 vLLM 백엔드보다 3.8배에서 5.5배 빠르게 답합니다. Vela 3는 추출을 하며, 이런 질문에서 Flide가 해당 릴리스보다 2.2~10.3배 빠릅니다. Fish ATD는 실시간 오디오를 받으며, H200 한 장으로 약 88개 스트림을 실시간으로 처리합니다(릴리스는 약 5개).

| 모델 | 입력 | DI | MultiRC | QuALITY |
|---|---|---:|---:|---:|
| [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0) | 텍스트 | 1.4× | 1.3× | 1.3× |
| [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7) | 텍스트 | 3.7× | 9.3× | 2.6× |
| [APUS Reflex](https://huggingface.co/apus-ailab/APUS_Reflex2.2) | 텍스트 | 1.2× | 2.5× | 1.1× |
| [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) | 텍스트, 이미지 | ~3.2× | ~7.6× | ~1.6× |
| [Bespoke-Nimble](https://huggingface.co/bespokelabs/Nimble-v4-max) | 텍스트 | ~2.1× | ~1.8× | ~1.5× |
| [cerno](https://huggingface.co/apertixai/cerno-27b) | 텍스트 | ~3.3× | ~8.1× | ~1.1× |
| [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304) | 텍스트, 이미지 | | | |
| [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6) | 텍스트, 이미지 | ~1.8× | ~1.3× | ~1.2× |
| [Copernicus](https://huggingface.co/Poindexter-Labs/Copernicus-31B) | 텍스트 | 1.4× | 2.0× | 1.4× |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B), [d1-3B](https://huggingface.co/LiquidAI/d1-3B), [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | 텍스트, 이미지, 오디오 | ~1.8× | ~1.3× | ~1.2× |
| [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) | 텍스트, 이미지 | ~4.5× | ~2.2× | ~1.7× |
| [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8) | 텍스트 | ~1.4× | ~4.2× | ~1.2× |
| [Decision 2.0](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) | 텍스트 | 4.5× | 5.9× | 2.8× |
| [Drex](https://huggingface.co/nace-ai/drex-v2.0) | 텍스트, 이미지 | ~2.8× | ~6.2× | ~1.5× |
| [Fish ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) | 실시간 오디오 | | | |
| [FlexDM](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1) | 텍스트 | ~1.2× | ~1.6× | ~1.9× |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) | 텍스트, 이미지 | ~1.3× | ~1.7× | ~1.0× |
| [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b) | 텍스트, 이미지 | ~4.1× | ~1.6× | ~1.6× |
| [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) | 텍스트, 이미지 | 4.4× | | 1.5× |
| [JADE](https://huggingface.co/theunnecessarythings/JADE) | 텍스트 | 2.0× | 9.2× | 1.7× |
| [JDI-Decision](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) | 텍스트, 이미지 | 1.3× | 2.8× | 1.3× |
| [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae), [Jeff 1.0](https://huggingface.co/collections/jgeuter/jeff-10-6aca9c156b97a2fd63a73422) | 텍스트 | ~2.1× | ~3.0× | ~1.6× |
| [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a) | 텍스트 | ~2.1× | ~2.1× | ~1.5× |
| [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6) | 텍스트, 이미지 | 1.5× | 5.8× | 1.2× |
| [jiwo](https://huggingface.co/eljiwo/jiwo-4b) | 텍스트 | ~1.9× | ~5.9× | ~1.8× |
| [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) | 텍스트 | 1.0× | 1.2× | 1.1× |
| [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd) | 텍스트 | ~5.2× | ~1.4× | ~1.7× |
| [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5) | 텍스트, 이미지 | ~1.5× | ~4.3× | ~1.4× |
| [kudhab](https://huggingface.co/plantwaterer/kudhab) | 텍스트 | 1.1× | 1.2× | 1.1× |
| [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8) | 텍스트 | 2.3× | 8.6× | 1.2× |
| [liquamen](https://huggingface.co/plantwaterer/liquamen) | 텍스트 | ~1.7× | ~1.9× | ~1.7× |
| [Logits Sigma](https://huggingface.co/logitshq/Logits-Sigma-1) | 텍스트 | 1.1× | 1.4× | 1.0× |
| [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) | 텍스트, 이미지 | 1.7× | 7.1× | 1.2× |
| [Lychee](https://huggingface.co/LycheeAI/Lychee-27B) | 텍스트 | 1.4× | 1.5× | 1.4× |
| [mammoth](https://huggingface.co/baselabs/mammoth-1) | 텍스트, 이미지 | ~5.4× | ~4.2× | ~2.7× |
| [mogan](https://huggingface.co/moganai/mogan-decision-31B-it) | 텍스트 | 1.6× | 8.5× | 1.8× |
| [munku](https://huggingface.co/plantwaterer/munku) | 텍스트 | 1.8× | 1.9× | 1.7× |
| [Nemotron Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | 텍스트 | 1.1× | 1.0× | 1.0× |
| [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) | 텍스트, 이미지, 동영상 | ~6.8× | 7.3× | 4.7× |
| [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) | 텍스트 | 4.2× | 5.0× | ~1.5× |
| [PKU-KCL-Meteor-v1.5-0.8B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-0.8B), [PKU-KCL-Meteor-v1.5-2B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B) | 텍스트 | ~5.5× | ~1.8× | ~1.8× |
| [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | 텍스트, 이미지 | ~2.2× | ~1.4× | ~1.3× |
| [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) | 텍스트 | ~3.9× | ~7.1× | ~1.6× |
| [Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev), [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | 오디오 | | | |
| [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e), [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | 텍스트 | ~1.5× | ~4.4× | ~1.2× |
| [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) | 텍스트, 이미지 | ~2.1× | ~4.8× | ~1.3× |
| [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) | 텍스트 | ~1.4× | ~7.3× | ~1.1× |
| [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) | 텍스트 | 5.7× | 3.8× | 2.7× |
| [Senova](https://huggingface.co/WangSenQWQ/Senova-4B) | 텍스트 | 3.1× | 28.1× | 1.2× |
| [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586) | 텍스트 | ~2.1× | ~6.0× | ~2.2× |
| [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82) | 텍스트 | 2.6× | 1.1× | 1.2× |
| [stealth-sheep-2b-release](https://huggingface.co/yabel/stealth-sheep-2b-release) | 텍스트, 이미지 | 4.7× | 2.3× | 1.7× |
| [Strands Decider](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | 텍스트, 이미지 | ~3.3× | ~2.4× | ~1.9× |
| [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b) | 텍스트 | 3.3× | 11.9× | 3.0× |
| [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d) | 텍스트, 이미지 | ~6.2× | ~4.2× | ~2.5× |
| [this-that](https://huggingface.co/flock-io/this-that-model-1.0) | 텍스트 | 4.3× | 1.5× | 2.0× |
| [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | 텍스트, 이미지 | 1.6× | 8.4× | 1.5× |
| [Turion](https://huggingface.co/turion-ai/turion-jev-31b) | 텍스트 | 1.1× | 1.1× | 1.0× |
| [vela3-flash](https://huggingface.co/vllm-sr/vela3-flash), [vela3-mini](https://huggingface.co/vllm-sr/vela3-mini), [vela3-lite](https://huggingface.co/vllm-sr/vela3-lite) | 텍스트, 이미지 |  |  |  |
| [Wald](https://huggingface.co/collections/org2ai/wald) | 텍스트 | 1.6× | 12.7× | 1.5× |
| [Xor](https://huggingface.co/juspay/Xor-26B-A4B) | 텍스트, 이미지, 동영상 | 2.5× | 6.2× | 2.8× |

## 옵션

| 옵션 | 설명 |
|---|---|
| `--session-cache-gb 40` | 이전 요청의 상태를 유지해 에이전트의 다음 단계는 새 부분만 읽고, 시작이 같은 요청은 그 부분을 한 번만 계산합니다 |
| `--batch-invariant` | 어떤 요청과 함께 배치되어도 같은 요청은 비트 단위로 같은 결과를 냅니다. 속도는 조금 느려집니다 |
| `--quantize fp8` | NVIDIA Ada, Hopper, Blackwell GPU에서 Qwen2.5, Qwen3, Qwen3.5, Gemma 4를 FP8로 실행합니다 |
| `--quantize int8` | NVIDIA Ampere 이후 GPU와 AMD Instinct GPU에서 Qwen2.5, Qwen3, Qwen3.5, Gemma 4를 int8로 실행합니다. `--batch-invariant`를 함께 쓰면 어떤 부하에서도 비트 단위로 같은 결과를 냅니다 |
| `--frontends 2` | HTTP, 렌더링, 토큰화를 전용 프로세스 두 개에서 처리합니다. 클라이언트가 많을 때 유용합니다 |

## 💬 커뮤니티

| 채널 | 용도 |
| --- | --- |
| <a href="https://www.reddit.com/r/FlideCommunity/"><img alt="Reddit" src="https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white"></a> | 질문, 내 GPU에서 잰 속도 공유, Flide로 만든 것 소개 |
| <a href="https://github.com/OmniJev/Flide/issues"><img alt="Issues" src="https://img.shields.io/badge/GitHub-Issues-24292F?style=flat-square&logo=github&logoColor=white"></a> | 버그 신고와 기능 요청 |
| <a href="https://github.com/OmniJev/Flide/pulls"><img alt="Pull requests" src="https://img.shields.io/badge/GitHub-Pull_requests-8250DF?style=flat-square&logo=github&logoColor=white"></a> | 새 모델, 커널, 수정 제안. PR 환영합니다 |
| <a href="https://docs.flide.org"><img alt="Docs" src="https://img.shields.io/badge/Docs-docs.flide.org-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white"></a> | 모든 모델, API, 옵션 |

## 라이선스

Apache-2.0. `flide/kernels/fla`에는 [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)(MIT)의 Gated DeltaNet 커널이, `flide/kernels/gdn.py`에는 그중 두 개에서 파생한 커널이 들어 있습니다. THIRD_PARTY_NOTICES에 이 커널들과 Flide가 사용하는 다른 코드를 정리해 두었습니다.

## 인용

연구에 Flide를 사용하셨다면 [논문](https://arxiv.org/abs/2610.42148)을 인용해 주세요.

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
