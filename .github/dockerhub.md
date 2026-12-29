![Flide: Extremely Fast Decision Inference with Exact State Forking](https://raw.githubusercontent.com/OmniJev/Flide/v0.2.6.post1/.github/assets/banner.svg)

| [![GitHub](https://img.shields.io/github/stars/OmniJev/Flide?style=flat-square&logo=github&logoColor=white&color=181717)](https://github.com/OmniJev/Flide) | [![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.42148) | [![PyPI](https://img.shields.io/pypi/v/flide?style=flat-square&logo=pypi&logoColor=white&color=3A86FF)](https://pypi.org/project/flide/) | [![Docker](https://img.shields.io/docker/pulls/omnijev/flide?style=flat-square&logo=docker&logoColor=white&color=2496ED)](https://hub.docker.com/r/omnijev/flide) |
|---|---|---|---|
| [![Website](https://img.shields.io/badge/Website-flide.org-00A890?style=flat-square&logo=googlechrome&logoColor=white)](https://flide.org) | [![Docs](https://img.shields.io/badge/Docs-latest-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white)](https://docs.flide.org) | [![Reddit](https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white)](https://www.reddit.com/r/FlideCommunity/) | [![License](https://img.shields.io/badge/License-Apache_2.0-EF476F?style=flat-square&logo=apache&logoColor=white)](https://github.com/OmniJev/Flide/blob/main/LICENSE) |
| [![NVIDIA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://docs.flide.org/install/) | [![AMD](https://img.shields.io/badge/AMD-ROCm-ED1C24?style=flat-square&logo=amd&logoColor=white)](https://docs.flide.org/install/#amd-gpus) | [![Apple silicon](https://img.shields.io/badge/Apple_silicon-MLX-000000?style=flat-square&logo=apple&logoColor=white)](https://docs.flide.org/install/#macs) | [![PyTorch](https://img.shields.io/badge/PyTorch-2.14%20%7C%202.15-5B6680?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org) |

[Flide](https://docs.flide.org) is fast inference infrastructure for Jev-style decision models. With exact state forking it is up to 9.5 times faster than vLLM and SGLang, and every answer is the one the model gives the question alone. It serves the Jev `/v1/systemone` API.

![9.5 times faster than vLLM and SGLang; exact state forking; extremely fast](https://raw.githubusercontent.com/OmniJev/Flide/v0.2.6.post1/.github/assets/highlights.svg)

![One state forked into three questions, each answered in one forward pass](https://raw.githubusercontent.com/OmniJev/Flide/v0.2.6.post1/.github/assets/answers.svg)

## 🔥 News

- 🧩 **2026-12-28** We added Fish Audio's live turn detection [Fish ATD](https://docs.flide.org/models/fish_atd/) in Flide 0.2.6.post1, 19 times as fast as its release on 32 streams.
- 🧩 **2026-12-24** We added information extraction with [Vela 3](https://docs.flide.org/models/vela3/), up to 10.3 times as fast as its release, and NVIDIA's [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) in Flide 0.2.6.
- ⚡ **2026-12-18** We added [d3 v3.1](https://huggingface.co/vllm-sr/d3), [APUS Reflex 2.2](https://huggingface.co/apus-ailab/APUS_Reflex2.2), [Piccolo-27B](https://huggingface.co/agentscope-ai/Piccolo-27B), [oenogarum](https://huggingface.co/plantwaterer/oenogarum), [munku](https://huggingface.co/plantwaterer/munku), [PKU-KCL-Meteor](https://docs.flide.org/models/meteor/), [Stealth Sheep](https://docs.flide.org/models/stealth_sheep/) and faster [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) live streams in Flide 0.2.5, up to 8.5 times as fast as their releases.

Earlier news is on [GitHub](https://github.com/OmniJev/Flide#-news).

## Quick start

The image holds Flide, PyTorch and torchvision, and no model. The host needs only the GPU driver (NVIDIA, or amdgpu for `rocm`).

| Tag | PyTorch | Platforms |
|---|---|---|
| `latest`, and each release by number (`0.2.6.post1`) | CUDA 13 build, NVIDIA driver 580 or newer | linux/amd64, linux/arm64 |
| `cu126`, and each release by number (`0.2.6.post1-cu126`) | CUDA 12.6 build, older NVIDIA drivers | linux/amd64 |
| `rocm`, and each release by number (`0.2.6.post1-rocm`) | ROCm 7.2 build, AMD Instinct GPUs (MI210) | linux/amd64 |

```bash
mkdir -p ~/.cache/huggingface
docker run --gpus all -p 8000:8000 \
  --user $(id -u):$(id -g) \
  -v ~/.cache/huggingface:/data/hf \
  omnijev/flide serve --model OmniJev/OneJev1.6-0.8B
```

Everything after the image name is the `flide` command, so every option of [`flide serve`](https://docs.flide.org/serving/serve/) works the same way. Models download into the mounted Hugging Face cache at the first start. `-e HF_TOKEN` passes a token for gated models, and `-e FLIDE_API_KEY` turns on the server's key check.

Ask it something:

```bash
curl -s localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "Order #1182 arrived with a cracked screen. The customer asks for a refund.",
  "questions": {
    "action": {"type": "choice", "instructions": "What should support do next?",
               "criteria": {"refund": "refund the order", "replace": "send a replacement", "escalate": "ask a human"}},
    "urgent": {"type": "noul", "instructions": "Does this need a reply within the hour?"}
  }
}'
```

On a cluster without Docker, Apptainer runs the same image: see [Installation](https://docs.flide.org/install/#apptainer). Without a container, `uv pip install flide` installs it.

## Example

Flide answers eight questions for each of 10,000 emails in only 28 s. The [email triage demo](https://github.com/OmniJev/Flide/tree/main/examples) has the code to run it yourself.

![An email and its eight answers, all from one forward pass](https://raw.githubusercontent.com/OmniJev/Flide/v0.2.6.post1/examples/answers.gif)

![Time for one email and for 10,000 emails, Flide against three other engines](https://raw.githubusercontent.com/OmniJev/Flide/v0.2.6.post1/examples/chart.png)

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
| [![Reddit](https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white)](https://www.reddit.com/r/FlideCommunity/) | Ask questions, post speed numbers from your GPU and show what you built with Flide |
| [![Issues](https://img.shields.io/badge/GitHub-Issues-24292F?style=flat-square&logo=github&logoColor=white)](https://github.com/OmniJev/Flide/issues) | Report bugs and request features |
| [![Pull requests](https://img.shields.io/badge/GitHub-Pull_requests-8250DF?style=flat-square&logo=github&logoColor=white)](https://github.com/OmniJev/Flide/pulls) | Send new models, kernels and fixes. PRs welcome. |
| [![Docs](https://img.shields.io/badge/Docs-docs.flide.org-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white)](https://docs.flide.org) | Every model, the API and all options |

## License

Apache-2.0. `flide/kernels/fla` holds the Gated DeltaNet kernels of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT), and `flide/kernels/gdn.py` a kernel derived from two of them; THIRD_PARTY_NOTICES lists them with the other code Flide builds on.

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
