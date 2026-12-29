<p align="center">
  <img alt="Flide：厳密な状態フォークによる超高速な意思決定推論" src="ja/banner.svg" width="100%">
</p>

<p align="center"><a href="../../README.md">English</a> · <a href="README_zh.md">简体中文</a> · <b>日本語</b> · <a href="README_ko.md">한국어</a></p>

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

<p align="center"><a href="#-ニュース">ニュース</a> · <a href="#クイックスタート">クイックスタート</a> · <a href="#モデル">モデル</a> · <a href="#オプション">オプション</a> · <a href="#-コミュニティ">コミュニティ</a></p>

[Flide](https://docs.flide.org) は Jev 型の意思決定モデルのための高速な推論基盤です。厳密な状態分岐により vLLM や SGLang より最大 9.5 倍速く、どの答えもモデルがその質問だけに答えたときと同じです。API は Jev の `/v1/systemone` です。

<p align="center">
  <img alt="vLLM と SGLang より 9.5 倍高速、厳密な状態フォーク、超高速" src="ja/highlights.svg" width="100%">
</p>

<p align="center">
  <img alt="1 つの状態を 3 つの質問に分岐し、1 回の順伝播でそれぞれの答えを出す" src="ja/answers.svg" width="100%">
</p>


## 🔥 ニュース

- 🧩 **2026-12-28** Flide 0.2.6.post1 で、Fish Audio のリアルタイム発話終了検出モデル [Fish ATD](https://docs.flide.org/models/fish_atd/)（32 ストリーム同時でリリース版より 19 倍高速）を追加しました。
- 🧩 **2026-12-24** Flide 0.2.6 で、情報抽出モデルの [Vela 3](https://docs.flide.org/models/vela3/)（リリース版より最大 10.3 倍高速）と NVIDIA の [Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) に対応しました。
- ⚡ **2026-12-18** Flide 0.2.5 で [d3 v3.1](https://huggingface.co/vllm-sr/d3)、[APUS Reflex 2.2](https://huggingface.co/apus-ailab/APUS_Reflex2.2)、[Piccolo-27B](https://huggingface.co/agentscope-ai/Piccolo-27B)、[oenogarum](https://huggingface.co/plantwaterer/oenogarum)、[munku](https://huggingface.co/plantwaterer/munku)、[PKU-KCL-Meteor](https://docs.flide.org/models/meteor/)、[Stealth Sheep](https://docs.flide.org/models/stealth_sheep/) と、より速い [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) のライブストリームに対応し、それぞれのリリース版より最大 8.5 倍速くなりました。

<details><summary>過去のニュース</summary>

- 🧩 **2026-12-10** Flide 0.2.4 で [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d)、[cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304)、[Sieve-31B-v4](https://huggingface.co/sthanika-ai/Sieve-31B-v4)、[Sieve-9B-v3](https://huggingface.co/sthanika-ai/Sieve-9B-v3) に対応し、それぞれのリリース版より最大 9.4 倍速くなりました。[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) は vLLM より最大 7.4 倍速くなりました。
- 🧩 **2026-12-07** Flide 0.2.3 で [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) と FunAudioLLM の [Qwen-Audio-Jev](https://docs.flide.org/models/qwen_audio_jev/) に対応し、vLLM よりそれぞれ最大 7.2 倍と 5.5 倍速くなりました。
- 🎧 **2026-12-01** Flide 0.2.2 で音声に対応し、LiquidAI の [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) と [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M)、そして [Jeff](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae) のモデルが使えるようになりました。
- 🍎 **2026-11-29** Flide 0.2.1 で Apple シリコンの [Mac](https://docs.flide.org/install/#macs) に MLX で対応しました。
- 🚀 **2026-11-27** Flide 0.2.0 で AMD Instinct GPU に対応し、MI210 1 枚で vLLM より最大 6.9 倍速く答えます。
- 💬 **2026-11-26** Flide 0.1.22 で [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) と [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) のチャットモデル、[kev-0.5b](https://huggingface.co/jaredpalmer/kev-0.5b)、[kev-0.6b](https://huggingface.co/jaredpalmer/kev-0.6b)、[Decision-2.0-Kai-0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B)、[clef-omni](https://huggingface.co/Cloudflare/clef-omni) のテキスト部分と、密な Qwen3.5 の `--quantize int8` に対応しました。
- 🧩 **2026-11-24** Flide 0.1.21 で [kudhab](https://huggingface.co/plantwaterer/kudhab)、[joey-1](https://huggingface.co/baselabs/joey-1)、[KnowLine-4B-Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5)、小さいサイズの [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) モデルと `flide serve` のリクエスト上限に対応しました。
- 🤖 **2026-11-23** Flide 0.1.20 で Gemma 4 のエージェントセッションに対応しました。
- 🐳 **2026-11-22** Flide 0.1.19 で [Copernicus-31B](https://huggingface.co/Poindexter-Labs/Copernicus-31B)、[liquamen](https://huggingface.co/plantwaterer/liquamen)、[Logits-Sigma-1](https://huggingface.co/logitshq/Logits-Sigma-1)、[turion-jev-31b](https://huggingface.co/turion-ai/turion-jev-31b) に対応し、[d1-2B](https://huggingface.co/LiquidAI/d1-2B) が画像を読めるようになり、[Docker イメージ](https://hub.docker.com/r/omnijev/flide)も公開しました。
- 💾 **2026-11-21** Flide 0.1.18 で [cerno-27b-v1.1](https://huggingface.co/apertixai/cerno-27b-v1.1)、[KnowLine-31B-Gen2](https://huggingface.co/PelaAI/KnowLine-31B-Gen2)、[Jeffan-27B-1211](https://huggingface.co/tattrongvu/Jeffan-27B-1211) に対応し、オプションの session cache を追加しました。
- 🧩 **2026-11-20** Flide 0.1.17 で [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) に対応し、テンソル並列の GPU メモリ使用量を減らしました。
- 🧩 **2026-11-13** Flide 0.1.16 で [d3](https://huggingface.co/vllm-sr/d3-turbo)、[karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039)、[this-that](https://huggingface.co/flock-io/this-that-model-1.0) の 3 つの意思決定モデルファミリーを追加し、LiquidAI の [d1-2B](https://huggingface.co/LiquidAI/d1-2B) に対応しました。
- 🪶 **2026-11-12** Flide 0.1.15 で LiquidAI の [d1-3B](https://huggingface.co/LiquidAI/d1-3B) に対応し、Gemma 4 も `--quantize fp8` で FP8 で動くようになり、Gemma 4 12B が 24 GB のカード 1 枚に収まります。
- 🖼️ **2026-11-12** Flide 0.1.14 で [GLiDE-9B](https://huggingface.co/fastino/GLiDE-9B)、[GLiDE-27B](https://huggingface.co/fastino/GLiDE-27B) に対応し、GLiDE-27B は画像も読めます。
- ⚡ **2026-11-11** Flide 0.1.13 で [FlexDM-LoRA-v2.1](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1)、[Sieve-31B-v3](https://huggingface.co/sthanika-ai/Sieve-31B-v3)、[JDI-Decision-V1](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) に対応し、RTX 40 シリーズ向けのコンパイル済みカーネルを同梱しました。
- ⚡ **2026-11-10** Flide 0.1.12 で [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b)、[Nimble-v4-max](https://huggingface.co/bespokelabs/Nimble-v4-max)、[clef-flash](https://huggingface.co/Cloudflare/clef-flash) に対応し、RTX 50 シリーズと RTX PRO 6000 向けのコンパイル済みカーネルを同梱しました。
- 📬 **2026-11-10** Flide 0.1.11 で[メール仕分けのデモ](https://github.com/OmniJev/Flide/tree/main/examples)を追加しました。H200 1 枚で 1 万通のメールそれぞれの 8 つの質問に 28 秒で答えます。
- 🖼️ **2026-11-09** Flide 0.1.10 で [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0)、[Darwin-27B-RSI-Decision](https://huggingface.co/FINAL-Bench/Darwin-27B-RSI-Decision)、[KnowLine-31B-Gen1.5](https://huggingface.co/PelaAI/KnowLine-31B-Gen1.5) に対応し、KnowLine ファミリーが画像を読めるようになりました。
- 🔌 **2026-11-09** Flide 0.1.9 で [pplx-decider-v1.1-27b](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b)、[AutoTrust-Decider-Pro-35B](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-35B) に対応し、`/v1/systemone` が 1 つのリクエスト本文で複数のリクエストを受け付けるようになりました。
- 🧩 **2026-11-08** Flide 0.1.8 で [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98)、[Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6) の 2 つの意思決定モデルファミリーを追加し、[drex-max-v1](https://huggingface.co/nace-ai/drex-max-v1) にも対応しました。
- 📄 **2026-11-02** 論文 [Flide: Accelerating Decision Inference with Exact State Forking](https://arxiv.org/abs/2610.42148) を arXiv で公開しました。
- 🧩 **2026-10-29** Flide 0.1.7 で [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b)、[Wald](https://huggingface.co/collections/org2ai/wald)、[Xor](https://huggingface.co/juspay/Xor-26B-A4B) の 3 つの意思決定モデルファミリーを追加し、[KnowLine-26B-A4B](https://huggingface.co/PelaAI/KnowLine-26B-A4B-Gen2.5) などの Gemma 4 の混合エキスパートモデルに対応しました。
- ✅ **2026-10-29** Flide 0.1.6 で [Drex](https://huggingface.co/nace-ai/drex-v2.0)、[KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5) の 2 つの意思決定モデルファミリーを追加し、新しい `flide verify` で自分のモデルとリクエストの正確な分岐を確認できるようになりました。
- 🧩 **2026-10-28** Flide 0.1.5 で [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a)、[JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6)、[Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd)、[Lychee](https://huggingface.co/LycheeAI/Lychee-27B)、[pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2)、[StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82) の 6 つの意思決定モデルファミリーを追加し、[Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) と [mammoth](https://huggingface.co/baselabs/mammoth-1) で画像入力にも対応しました。
- 🧩 **2026-10-26** Flide 0.1.4 で [cerno](https://huggingface.co/apertixai/cerno-27b)、[JADE](https://huggingface.co/theunnecessarythings/JADE)、[Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8)、[mammoth](https://huggingface.co/baselabs/mammoth-1)、[Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586) の 5 つの意思決定モデルファミリーを追加し、[Quyet-1.0-Large](https://huggingface.co/chinhnc/Quyet-1.0-Large) にも対応しました。
- 🧩 **2026-10-26** Flide 0.1.3 で [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7)、[Bespoke-Nimble](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B-v3)、[Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8)、[jiwo](https://huggingface.co/eljiwo/jiwo-4b)、[Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6)、[mogan](https://huggingface.co/moganai/mogan-decision-31B-it)、[Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6)、[Senova](https://huggingface.co/WangSenQWQ/Senova-4B) の 8 つの意思決定モデルファミリーを追加し、LoRA アダプターもそのまま提供できるようになりました。
- 🧩 **2026-10-25** Flide 0.1.2 で [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004)、[torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) の 2 つの意思決定モデルファミリーを追加し、1 問あたり最大 256 個の選択肢に対応しました。
- 🎉 **2026-10-24** Flide 0.1.0 を [PyPI](https://pypi.org/project/flide/) で公開しました。[Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) と [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) のチャットモデル、[OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) と [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) の意思決定モデルに対応しています。ぜひお試しください。

</details>

## クイックスタート

Flide は Linux または Windows の WSL2 上の NVIDIA GPU、Linux 上の AMD Instinct GPU、Apple シリコンの Mac で動きます。uv でインストールするか、Docker イメージを取得してください。

```bash
uv pip install flide
```

```bash
docker pull omnijev/flide
```

各モデルの使い方、画像、API、すべてのオプションは[ドキュメント](https://docs.flide.org)を参照してください。AMD GPU では先に ROCm 版の PyTorch を入れてください。手順は [AMD GPUs](https://docs.flide.org/install/#amd-gpus) にあります。Mac では Qwen3.5 の dense モデル、それをもとにした意思決定モデル、d1-2B、d1-3B、d1-Omni-2B のテキスト、そして Qwen-Audio-3.1-Jev-Tiny の音声が動きます。詳しくは [Macs](https://docs.flide.org/install/#macs) にあります。

## 例

Flide は 1 万通のメールそれぞれの 8 つの質問に、わずか 28 秒で答えます。[メール仕分けのデモ](https://github.com/OmniJev/Flide/tree/main/examples)に自分で動かすためのコードがあります。

<p align="center">
  <img alt="1 通のメールと 8 つの答え、すべて 1 回の順伝播から" src="../../examples/answers.gif" width="100%">
</p>

<p align="center">
  <img alt="1 通と 1 万通のメールにかかる時間、Flide とほかの 3 つのエンジン" src="../../examples/chart.png" width="100%">
</p>

H200 1 枚と OneJev1.6-0.8B で、Flide は 1 通を 10.0 ms、1 万通を 28 秒で答えます。ほかのエンジンで最速のものと比べて、それぞれ 3.5 倍と 4.1 倍の速さです。

## モデル

最後の 3 列は、1 リクエストに答えるのに Flide がリリース付属のエンジンより何倍速いかを示し、各データセットのリクエストの中央値レイテンシを H200 1 枚で測っています。DI は Decision Index です。チャットモデルと Nemotron Decision は vLLM と SGLang の速いほう（vLLM が受け付けない Qwen2.5 は SGLang、Qwen4 は vLLM）、OneJev は Flide の前に使っていた qev と比べ、KnowLine 4B、KnowLine 35B と Turion はリリース版と同じく FP8（`--quantize fp8`）で動かしています。T-Decision は FP8 チェックポイントで測り、cerno v1 は A40 で測ったので速度はそのページにあります。GLiDE、Nimble-v4-max と d1 の型付き質問は `uv pip install flide-contrib` で入ります。~ の付いた値は試したサイズの平均です。Qwen-Audio-Jev は音声だけを受け取り、公式テストセットと FLEURS では Flide が vLLM バックエンドより 3.8 倍から 5.5 倍速く答えます。Vela 3 は抽出を行い、こうした質問では Flide がそのリリースより 2.2〜10.3 倍高速です。Fish ATD はライブ音声を受け取り、H200 1 枚で約 88 ストリームをリアルタイムに処理できます（リリース版は約 5）。

| モデル | 入力 | DI | MultiRC | QuALITY |
|---|---|---:|---:|---:|
| [Ainvest-Decision](https://huggingface.co/Ainvest-World/Ainvest-Decision-27b-v1.0) | テキスト | 1.4× | 1.3× | 1.3× |
| [AJev](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora7) | テキスト | 3.7× | 9.3× | 2.6× |
| [APUS Reflex](https://huggingface.co/apus-ailab/APUS_Reflex2.2) | テキスト | 1.2× | 2.5× | 1.1× |
| [AutoTrust](https://huggingface.co/collections/autotrust/autotrust-decision-models-6ada7050d1462de6733b7f98) | テキスト、画像 | ~3.2× | ~7.6× | ~1.6× |
| [Bespoke-Nimble](https://huggingface.co/bespokelabs/Nimble-v4-max) | テキスト | ~2.1× | ~1.8× | ~1.5× |
| [cerno](https://huggingface.co/apertixai/cerno-27b) | テキスト | ~3.3× | ~8.1× | ~1.1× |
| [cerno v1](https://huggingface.co/collections/apertixai/cerno-text-and-multimodal-decision-models-6b12fdb306547e3f4c09d304) | テキスト、画像 | | | |
| [Clef](https://huggingface.co/collections/Cloudflare/clef-6ac429cac15d70ee2af5d1c6) | テキスト、画像 | ~1.8× | ~1.3× | ~1.2× |
| [Copernicus](https://huggingface.co/Poindexter-Labs/Copernicus-31B) | テキスト | 1.4× | 2.0× | 1.4× |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B), [d1-3B](https://huggingface.co/LiquidAI/d1-3B), [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | テキスト、画像、音声 | ~1.8× | ~1.3× | ~1.2× |
| [d3](https://huggingface.co/collections/vllm-sr/decision-30-6aca5f47b0d942380f6e4a64) | テキスト、画像 | ~4.5× | ~2.2× | ~1.7× |
| [Darwin](https://huggingface.co/collections/FINAL-Bench/ztc-models-jev-ecosystems-6aafa630afd69b39ead55aa8) | テキスト | ~1.4× | ~4.2× | ~1.2× |
| [Decision 2.0](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) | テキスト | 4.5× | 5.9× | 2.8× |
| [Drex](https://huggingface.co/nace-ai/drex-v2.0) | テキスト、画像 | ~2.8× | ~6.2× | ~1.5× |
| [Fish ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) | ライブ音声 | | | |
| [FlexDM](https://huggingface.co/1000luca/FlexDM-LoRA-v2.1) | テキスト | ~1.2× | ~1.6× | ~1.9× |
| [Gemma 4](https://huggingface.co/collections/google/gemma-4-69ce8ad93186d46744cb42f1) | テキスト、画像 | ~1.3× | ~1.7× | ~1.0× |
| [GLiDE](https://huggingface.co/collections/fastino/glide-6ada5467fb7eb6ac014fcc4b) | テキスト、画像 | ~4.1× | ~1.6× | ~1.6× |
| [Intern-Decision](https://huggingface.co/collections/internlm/intern-decision-6ab75776af19ca84df0bc004) | テキスト、画像 | 4.4× | | 1.5× |
| [JADE](https://huggingface.co/theunnecessarythings/JADE) | テキスト | 2.0× | 9.2× | 1.7× |
| [JDI-Decision](https://huggingface.co/JoyIndustrial/JDI-Decision-V1) | テキスト、画像 | 1.3× | 2.8× | 1.3× |
| [Jeff 1.1](https://huggingface.co/collections/jgeuter/jeff-11-6ada6708f3ed49beaf0f97ae), [Jeff 1.0](https://huggingface.co/collections/jgeuter/jeff-10-6aca9c156b97a2fd63a73422) | テキスト | ~2.1× | ~3.0× | ~1.6× |
| [Jeffan](https://huggingface.co/collections/tattrongvu/decision-model-6ad5c85a79bd246cc1c18c4a) | テキスト | ~2.1× | ~2.1× | ~1.5× |
| [JevAny](https://huggingface.co/collections/SimpleJev/jevany-adaptive-decision-systems-6abc8fd39266b1c17b11b4e6) | テキスト、画像 | 1.5× | 5.8× | 1.2× |
| [jiwo](https://huggingface.co/eljiwo/jiwo-4b) | テキスト | ~1.9× | ~5.9× | ~1.8× |
| [karpo](https://huggingface.co/collections/MachinePulseAI/karpo-decision-6aec94535bd0ce02a8821039) | テキスト | 1.0× | 1.2× | 1.1× |
| [Kev](https://huggingface.co/collections/jaredpalmer/kev-6aad9d0ea49f2589665e07cd) | テキスト | ~5.2× | ~1.4× | ~1.7× |
| [KnowLine](https://huggingface.co/PelaAI/KnowLine-35B-A3B-Gen1.5) | テキスト、画像 | ~1.5× | ~4.3× | ~1.4× |
| [kudhab](https://huggingface.co/plantwaterer/kudhab) | テキスト | 1.1× | 1.2× | 1.1× |
| [Linne](https://huggingface.co/collections/PNPM244/decision-model-6ad363fb3351cecf1112a5a8) | テキスト | 2.3× | 8.6× | 1.2× |
| [liquamen](https://huggingface.co/plantwaterer/liquamen) | テキスト | ~1.7× | ~1.9× | ~1.7× |
| [Logits Sigma](https://huggingface.co/logitshq/Logits-Sigma-1) | テキスト | 1.1× | 1.4× | 1.0× |
| [Lumma](https://huggingface.co/collections/FrontiersMind/lumma-decision-models-6ab6356434b3db6856ec7ae6) | テキスト、画像 | 1.7× | 7.1× | 1.2× |
| [Lychee](https://huggingface.co/LycheeAI/Lychee-27B) | テキスト | 1.4× | 1.5× | 1.4× |
| [mammoth](https://huggingface.co/baselabs/mammoth-1) | テキスト、画像 | ~5.4× | ~4.2× | ~2.7× |
| [mogan](https://huggingface.co/moganai/mogan-decision-31B-it) | テキスト | 1.6× | 8.5× | 1.8× |
| [munku](https://huggingface.co/plantwaterer/munku) | テキスト | 1.8× | 1.9× | 1.7× |
| [Nemotron Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | テキスト | 1.1× | 1.0× | 1.0× |
| [OneJev](https://huggingface.co/collections/OmniJev/onejev16-6ad27669cb868abe0516486d) | テキスト、画像、動画 | ~6.8× | 7.3× | 4.7× |
| [Open-Jev](https://huggingface.co/collections/ZefanCai/open-jev-6ab049b9d43a267bae4dedc8) | テキスト | 4.2× | 5.0× | ~1.5× |
| [PKU-KCL-Meteor-v1.5-0.8B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-0.8B), [PKU-KCL-Meteor-v1.5-2B](https://huggingface.co/chiranko/PKU-KCL-Meteor-v1.5-2B) | テキスト | ~5.5× | ~1.8× | ~1.8× |
| [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | テキスト、画像 | ~2.2× | ~1.4× | ~1.3× |
| [Quyet](https://huggingface.co/collections/chinhnc/quyet-10-6ac1b597a9a6a6806bb01fa6) | テキスト | ~3.9× | ~7.1× | ~1.6× |
| [Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev), [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | 音声 | | | |
| [Qwen2.5](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e) と [Qwen3](https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f) | テキスト | ~1.5× | ~4.4× | ~1.2× |
| [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35-6992e3053c019221cf2d725f) | テキスト、画像 | ~2.1× | ~4.8× | ~1.3× |
| [Qwen4](https://huggingface.co/collections/Qwen/qwen4-6b121ec39986b528addf76fb) | テキスト | ~1.4× | ~7.3× | ~1.1× |
| [SearchJev](https://huggingface.co/SearchJev/SearchJev-0.8B) | テキスト | 5.7× | 3.8× | 2.7× |
| [Senova](https://huggingface.co/WangSenQWQ/Senova-4B) | テキスト | 3.1× | 28.1× | 1.2× |
| [Sieve](https://huggingface.co/collections/sthanika-ai/sieve-6abb93a61dd495f69811c586) | テキスト | ~2.1× | ~6.0× | ~2.2× |
| [StartLux](https://huggingface.co/collections/startlux-models/startlux-decision-v11-instant-6aca8158623e8e001724cc82) | テキスト | 2.6× | 1.1× | 1.2× |
| [stealth-sheep-2b-release](https://huggingface.co/yabel/stealth-sheep-2b-release) | テキスト、画像 | 4.7× | 2.3× | 1.7× |
| [Strands Decider](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) | テキスト、画像 | ~3.3× | ~2.4× | ~1.9× |
| [SynACK Decide](https://huggingface.co/SkyPanther/synack-decide-26b-a4b) | テキスト | 3.3× | 11.9× | 3.0× |
| [T-Decision](https://huggingface.co/collections/t-tech/t-decision-1-6b0d37e26c0e0ca9e300205d) | テキスト、画像 | ~6.2× | ~4.2× | ~2.5× |
| [this-that](https://huggingface.co/flock-io/this-that-model-1.0) | テキスト | 4.3× | 1.5× | 2.0× |
| [torchcast](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | テキスト、画像 | 1.6× | 8.4× | 1.5× |
| [Turion](https://huggingface.co/turion-ai/turion-jev-31b) | テキスト | 1.1× | 1.1× | 1.0× |
| [vela3-flash](https://huggingface.co/vllm-sr/vela3-flash), [vela3-mini](https://huggingface.co/vllm-sr/vela3-mini), [vela3-lite](https://huggingface.co/vllm-sr/vela3-lite) | テキスト、画像 |  |  |  |
| [Wald](https://huggingface.co/collections/org2ai/wald) | テキスト | 1.6× | 12.7× | 1.5× |
| [Xor](https://huggingface.co/juspay/Xor-26B-A4B) | テキスト、画像、動画 | 2.5× | 6.2× | 2.8× |

## オプション

| オプション | 内容 |
|---|---|
| `--session-cache-gb 40` | 以前のリクエストの状態を保持し、エージェントの次のステップは新しい部分だけを読みます。冒頭が同じリクエストは、冒頭を一度だけ計算します |
| `--batch-invariant` | どのリクエストと同じバッチでも、同じリクエストはビット単位で同じ結果になる（少し遅くなる） |
| `--quantize fp8` | NVIDIA の Ada、Hopper、Blackwell の GPU で Qwen2.5、Qwen3、Qwen3.5、Gemma 4 を FP8 で動かす |
| `--quantize int8` | NVIDIA の Ampere 以降の GPU と AMD Instinct GPU で Qwen2.5、Qwen3、Qwen3.5、Gemma 4 を int8 で動かす（`--batch-invariant` と併用すると、どの負荷でもビット単位で同じ結果になる） |
| `--frontends 2` | HTTP、レンダリング、トークン化を 2 つの専用プロセスで行う（クライアントが多いとき向け） |

## 💬 コミュニティ

| 場所 | 用途 |
| --- | --- |
| <a href="https://www.reddit.com/r/FlideCommunity/"><img alt="Reddit" src="https://img.shields.io/badge/Reddit-r%2FFlideCommunity-FF4500?style=flat-square&logo=reddit&logoColor=white"></a> | 質問、お使いの GPU で測った速度の共有、Flide で作ったものの紹介 |
| <a href="https://github.com/OmniJev/Flide/issues"><img alt="Issues" src="https://img.shields.io/badge/GitHub-Issues-24292F?style=flat-square&logo=github&logoColor=white"></a> | バグ報告と機能の要望 |
| <a href="https://github.com/OmniJev/Flide/pulls"><img alt="Pull requests" src="https://img.shields.io/badge/GitHub-Pull_requests-8250DF?style=flat-square&logo=github&logoColor=white"></a> | 新しいモデル、カーネル、修正の提案。PR 歓迎です |
| <a href="https://docs.flide.org"><img alt="Docs" src="https://img.shields.io/badge/Docs-docs.flide.org-1F5FD1?style=flat-square&logo=materialformkdocs&logoColor=white"></a> | すべてのモデル、API、オプション |

## ライセンス

Apache-2.0。`flide/kernels/fla` には [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)（MIT）の Gated DeltaNet カーネルが、`flide/kernels/gdn.py` にはそのうち 2 つから派生したカーネルが含まれます。THIRD_PARTY_NOTICES に、これらと Flide が利用しているほかのコードを記載しています。

## 引用

研究で Flide を使われた場合は、[論文](https://arxiv.org/abs/2610.42148)を引用してください。

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
