# Flide

Fast inference infrastructure for Jev-style decision models. With exact state forking it is up to 9.5 times faster
than vLLM and SGLang, and every answer is the one the model gives the question alone. It serves the Jev
`/v1/systemone` API.

[Docs](https://docs.flide.org) · [GitHub](https://github.com/OmniJev/Flide) · [Models](https://docs.flide.org/models/)

## Tags

| Tag | PyTorch | Platforms |
|---|---|---|
| `latest`, and each release by number (`0.2.1`) | CUDA 13 build, NVIDIA driver 580 or newer | linux/amd64, linux/arm64 |
| `cu126`, and each release by number (`0.2.1-cu126`) | CUDA 12.6 build, older NVIDIA drivers | linux/amd64 |
| `rocm`, and each release by number (`0.2.1-rocm`) | ROCm 7.2 build, AMD Instinct GPUs (MI210) | linux/amd64 |

The image holds Flide, PyTorch and torchvision, and no model. The host needs only the GPU driver (NVIDIA, or amdgpu for `rocm`).

## Run

```bash
mkdir -p ~/.cache/huggingface
docker run --gpus all -p 8000:8000 \
  --user $(id -u):$(id -g) \
  -v ~/.cache/huggingface:/data/hf \
  omnijev/flide serve --model OmniJev/OneJev1.6-0.8B
```

Everything after the image name is the `flide` command, so every option of
[`flide serve`](https://docs.flide.org/serving/serve/) works the same way. Models download into the mounted Hugging
Face cache at the first start. `-e HF_TOKEN` passes a token for gated models, and `-e FLIDE_API_KEY` turns on the
server's key check.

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

On a cluster without Docker, Apptainer runs the same image: see [Installation](https://docs.flide.org/install/#apptainer).

Apache-2.0.
