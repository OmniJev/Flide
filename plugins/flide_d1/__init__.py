"""d1 family (LiquidAI/d1-3B on LFM2-VL, LiquidAI/d1-2B on LFM3-VL): the release's prompt.py and runner.py.

A request is the state then each question in the checkpoint's chat turns, read at the answer slot right after the
assistant header: `<|startoftext|><|im_start|>user\\n`, the pictures' markup, the state (a string as it is, anything
else as indented JSON), a blank line, `QUESTION:`, then per question its text, its options and a reply line,
`<|im_end|>\\n<|im_start|>assistant\\n`. The state is the shared prefix and each question a branch; a request of one
question is tokenized whole, as the release reads it in one row. Each option scores the best float32 logit among its token
forms (yes, Yes, YES; a choice's code and the code after a space; a score's digit), and the answer is the softmax over
the options: a noul's P(yes), a choice's pick, a score's expected level. Pictures are capped at 1024 x 1024 pixels
(bicubic) and go through the checkpoint's processor, as the release does.

An LFM3 checkpoint (d1-2B) adds what its release does: special tokens' text in the state and the questions is broken by
a zero-width space after its first character; the reply opens with `<think></think>`; past 26 options a choice is
coded AA, AB and so on (`d1_codes` 2); every score is divided by `calibration.json`'s temperature before the softmax;
a score question answers its median level.
Its attention is "set" (`d1_attention`): up to `d1_set_size` questions packed after the state in one sequence, the
first tokenized with the state, each further one after `QUESTION:\n`, every one read at its last token. Its pictures
are capped at `d1_vision_max_pixels` and processed as its own LFM3-VL processor does (`lfm3_picture`); each heads the
state of every sequence as `<|vision_start|>`, one `<|image|>` per merge block, `<|vision_end|>`.

An LFM3-Omni checkpoint (d1-Omni-2B) also hears: `audio` lists clips (16-bit PCM WAV as data URLs or base64), after
the pictures at the head of the state, and a question's instructions may be a clip, `{"type": "audio", "data": ...}`,
which sits where its text would. A clip is averaged to mono, resampled to the feature extractor's rate (`resampled`,
torchaudio's windowed sinc) and read as its log-mel frames (`lfm3_audio`), as its processor does; its markup is
`<|vision_start|>`, one `<|audio|>` per eight frames, `<|vision_end|>`. A sequence holding a spoken question carries
its own media (Plan.vision a list).

A checkpoint whose release ships the typed questions (d1-2B, d1-Omni-2B: its pointer.py, box.py and parsing.py) also
answers text, number and date reads from the state, numbers estimated on a range, a box or every box of a thing in the
request's one picture, and a choice with `multiple` (reads.py). The release's code for these is ported in the package
flide-d1-typed, installed apart under the LFM Open License; without it such a checkpoint refuses typed questions
with a message naming the package, and answers the other three types as before.
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import re
from pathlib import Path
from typing import Any

from flide.api.answers import make_choice, make_noul, make_score
from flide.api.schema import SystemOneRequest, SystemOneResponse, Usage
from flide.formats import register
from flide.formats.base import Format, Plan, Read

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
BREAK = "\u200b"
LFM3 = ("lfm3", "lfm3_vl", "lfm3_omni")
YES_FORMS, NO_FORMS = ("yes", "Yes", "YES"), ("no", "No", "NO")
MAX_PIXELS = 1024 * 1024
HEAD = "logits"
# codes tried, in order, when an option's own code is not one token or is taken (the release's fallback pool)
POOL = ([chr(c) for c in range(ord("A"), ord("Z") + 1)] + [f"{i:02d}" for i in range(100)]
        + [chr(c) for c in range(ord("a"), ord("z") + 1)] + [f"#{i}" for i in range(200)]
        + [chr(a) + chr(b) for a in range(ord("A"), ord("Z") + 1) for b in range(ord("A"), ord("Z") + 1)])
PLACEHOLDER = re.compile(r"^opt\d+$")
VISION_START, IMAGE, VISION_END, AUDIO = "<|vision_start|>", "<|image|>", "<|vision_end|>", "<|audio|>"
SPOKEN = "\ue000"   # a spoken question's place in its text until its clip's markup replaces it
TYPED_PACKAGE = ("typed questions on d1 need the package flide-d1-typed (LFM Open License v1.0): "
                 "pip install flide-d1-typed")
# LFM3-Omni's feature extractor (Lfm3OmniFeatureExtractor), overridden by processor_config.json
LFM3_AUDIO = {"feature_extractor_type": "Lfm3OmniFeatureExtractor", "feature_size": 128, "sampling_rate": 16000,
              "n_fft": 400, "hop_length": 160, "win_length": 400, "log_floor": -12.0, "normalization_offset": 4.0,
              "normalization_divisor": 4.0, "encoder_stride": 8, "padding_value": 0.0}
# LFM3-VL's picture processor (Lfm3VlImageProcessor, the copy d1-2B ships), overridden by processor_config.json
LFM3_PICTURES = {"image_processor_type": "Lfm3VlImageProcessor", "patch_size": 16, "merge_size": 2,
                 "temporal_patch_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                 "rescale_factor": 1 / 255, "resample": 3, "size": {"shortest_edge": 65536, "longest_edge": 16777216}}


def _smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Both sides a multiple of `factor`, the area within the bounds, the aspect kept (the processor's smart_resize)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"a picture's aspect ratio must be under 200, got {max(height, width) / min(height, width)}")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def lfm3_picture(image, s: dict):
    """One RGB picture as LFM3-VL's processor gives it: resized (bicubic, antialiased, on its 8-bit pixels) to a grid of
    whole merge blocks, rescaled and normalized in float32, cut into patches in merge-block order, each patch repeated
    over the temporal axis. Returns (pixel_values [patches, 3 * t * p * p], image_grid_thw [1, 3], its tokens)."""
    import torch
    from torchvision.transforms.v2 import functional as tvF

    p, m, t = s["patch_size"], s["merge_size"], s["temporal_patch_size"]
    x = tvF.pil_to_tensor(image)[None]
    h, w = _smart_resize(x.shape[-2], x.shape[-1], p * m, s["size"]["shortest_edge"], s["size"]["longest_edge"])
    x = tvF.resize(x, [h, w], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    mean = torch.tensor(s["image_mean"]) * (1.0 / s["rescale_factor"])   # rescale and normalize fused, as the processor
    std = torch.tensor(s["image_std"]) * (1.0 / s["rescale_factor"])
    x = tvF.normalize(x.to(torch.float32), mean, std)
    gh, gw = h // p, w // p
    x = x.reshape(1, 3, gh // m, m, p, gw // m, m, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
    x = x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, t, -1, -1).reshape(gh * gw, 3 * t * p * p)
    return x, torch.tensor([[1, gh, gw]], dtype=torch.long), gh * gw // (m * m)


def read_wav(ref: str):
    """A clip's samples (channels, samples) in float32 and its rate, from a data URL or base64 string of a 16-bit PCM
    WAV file."""
    import wave

    import numpy as np

    from flide.formats.base import media_bytes

    if not isinstance(ref, str):
        raise ValueError("audio: each clip is a data URL or base64 string of a WAV file")
    try:
        with wave.open(io.BytesIO(media_bytes(ref, "audio"))) as f:
            if f.getsampwidth() != 2:
                raise ValueError("audio: 16-bit PCM WAV only")
            pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, f.getnchannels())
            return pcm.T.astype(np.float32) / 32768, f.getframerate()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"audio: not a readable WAV file ({exc})") from None


def resampled(wave, rate: int, target: int, zeros: int = 6, rolloff: float = 0.99):
    """A mono float32 waveform at `target` (channels averaged), resampled as the release's media.resampled (torchaudio's
    `functional.resample` by default: a Hann-windowed sinc over `zeros` zero crossings, cut at `rolloff` of the lower
    Nyquist, one filter per output phase)."""
    import numpy as np
    import torch

    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:   # (channels, samples) or (samples, channels): a clip never has more channels than samples
        wave = (wave.T if wave.shape[0] > wave.shape[1] else wave).mean(0)
    if rate == target:
        return wave
    gcd = math.gcd(int(rate), int(target))
    old, new = int(rate) // gcd, int(target) // gcd
    cut = min(old, new) * rolloff
    width = math.ceil(zeros * old / cut)
    t = torch.arange(0, -new, -1, dtype=torch.float32)[:, None, None] / new
    t = ((t + torch.arange(-width, width + old, dtype=torch.float32)[None, None] / old) * cut).clamp(-zeros, zeros)
    window = torch.cos(t * math.pi / zeros / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, torch.tensor(1.0), t.sin() / t) * (window * (cut / old))
    x = torch.nn.functional.pad(torch.from_numpy(wave)[None, None], (width, width + old))
    out = torch.nn.functional.conv1d(x, kernel, stride=old).transpose(1, 2).reshape(-1)
    return out[:math.ceil(new * len(wave) / old)].numpy()


def lfm3_audio(wave, s: dict, mel):
    """One mono clip at the extractor's rate as LFM3-Omni's feature extractor gives it: right-padded to whole hops, its
    power spectrogram (Hann window, no centering) through the mel filters `mel` [bins, mels], log10 floored, shifted
    and scaled, in float32. Returns (features [mels, frames], its tokens: one per `encoder_stride` frames)."""
    import torch

    x = torch.as_tensor(wave, dtype=torch.float32)
    n, fft, hop = x.shape[0], s["n_fft"], s["hop_length"]
    padded = fft if n < fft else n + (-(n - fft) % hop)
    x = torch.nn.functional.pad(x, (0, padded - n))
    spec = torch.stft(x, n_fft=fft, hop_length=hop, win_length=s["win_length"], window=torch.hann_window(s["win_length"]),
                      center=False, return_complex=True)
    power = spec.abs().square()
    log_mel = (mel.to(power.dtype).T @ power).log10().clamp(min=s["log_floor"])
    feats = (log_mel + s["normalization_offset"]) / s["normalization_divisor"]
    return feats, -(feats.shape[-1] // -s["encoder_stride"])


def _given(model) -> dict:
    """The fields a request set on a pydantic object, as the request wrote them."""
    if model is None:
        return {}
    if isinstance(model, dict):
        return model
    return {k: getattr(model, k) for k in model.model_fields_set} | dict(model.model_extra or {})


def option_codes(labels: list, scheme: int = 1) -> list[str]:
    """Native letters when the labels are letters, else A..Z, else 00.. (scheme 1) or A..Z then AA, AB.. (scheme 2)."""
    labs = [str(x).strip() for x in labels]
    if labs and all(len(k) == 1 and k.isalpha() for k in labs):
        return labs
    letters = [chr(ord("A") + i) for i in range(26)]
    if len(labs) <= 26:
        return letters[: len(labs)]
    if scheme == 2:
        return (letters + [a + b for a in letters for b in letters])[: len(labs)]
    return [f"{i:02d}" for i in range(len(labs))]


class _Hidden:
    """The final-norm hidden states at the read rows, left on the device: `finish` takes the logits of the few tokens
    each question reads, in float32 (the release rounds its logits to 16 bits, where two close options can tie)."""

    on_device = True

    def __init__(self, weight):
        self.weight = weight.detach()

    def __call__(self, h):
        return h


@register("d1")
class D1(Format):
    backbones = ("lfm2_vl", "lfm2", "lfm3_vl", "lfm3", "lfm3_omni")
    max_choice_options = 255

    def __init__(self, model_dir: str, tokenizer=None, max_request_tokens: int = 262144):
        import transformers

        self.model_dir = model_dir
        self.tokenizer = tokenizer or transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                                                                     trust_remote_code=False)
        bos = getattr(self.tokenizer, "bos_token", None)
        self.bos = bos if isinstance(bos, str) else ""
        self.max_request_tokens = int(max_request_tokens)
        self._ids: dict[str, int | None] = {}
        self.yes, self.no = self._forms(YES_FORMS), self._forms(NO_FORMS)
        if not self.yes or not self.no:
            raise ValueError("the tokenizer has no single-token yes/no")
        d = Path(model_dir)
        raw = json.loads((d / "config.json").read_text())
        self.lfm3 = raw.get("model_type") in LFM3
        self.hears = "audio_encoder_config" in raw   # LFM3-Omni: clips, and questions spoken as clips
        self.codes = int(raw.get("d1_codes", 1))
        attention = raw.get("d1_attention", "causal")
        if attention not in ("causal", "set"):
            raise ValueError(f"d1: attention {attention!r} is not supported")
        self.set_size = int(raw.get("d1_set_size", 4)) if attention == "set" else None
        self.lead = "<think></think>" if self.lfm3 else ""
        self.max_pixels = int(raw.get("d1_vision_max_pixels") or MAX_PIXELS)
        self.temperature = 1.0
        if (d / "calibration.json").is_file():
            cal = json.loads((d / "calibration.json").read_text())
            if cal.get("temperatures"):
                raise ValueError("d1: calibration temperatures per question kind are not supported yet")
            self.temperature = float(cal.get("default", 1.0))
        self._specials = None
        # typed questions (reads.py) where the release ships them: an LFM3 checkpoint under "set" with its pointer
        self.calibration = None
        self.typed_package = True
        if self.lfm3 and self.set_size and all((d / f).is_file() for f in ("pointer.py", "box.py", "parsing.py")):
            from .reads import TYPED_TYPES

            self.question_types = Format.question_types | TYPED_TYPES
            self.typed_package = importlib.util.find_spec("flide_d1_typed") is not None
        if "text" in self.question_types and self.typed_package:
            from flide_d1_typed.box import EDGE_READS
            from flide_d1_typed.calibration import Calibration
            from flide_d1_typed.prompt import PROMPTS

            tok = self.tokenizer
            tok.d1_codes, tok.d1_numbers = self.codes, bool(raw.get("d1_numbers", False))
            tok.d1_box_edges, tok.d1_prompt = raw.get("d1_box_edges") or "median", raw.get("d1_prompt") or 1
            if tok.d1_box_edges not in EDGE_READS or tok.d1_prompt not in PROMPTS:
                raise ValueError(f"d1: box edges {tok.d1_box_edges!r} or prompt {tok.d1_prompt!r} is not supported")
            if (d / "calibration.json").is_file():
                self.calibration = Calibration.load(d / "calibration.json")

    @classmethod
    def detect(cls, model_dir: str, config: Any, decision_config: dict | None) -> bool:
        d = Path(model_dir)
        if getattr(config, "model_type", None) not in cls.backbones:
            return False
        try:
            auto = json.loads((d / "config.json").read_text()).get("auto_map") or {}
        except (OSError, ValueError):
            return False
        return str(auto.get("AutoModel", "")).startswith("modeling_d1") and (d / "prompt.py").is_file()

    @property
    def processor(self):
        p = getattr(self, "_processor", None)
        if p is None:
            import transformers

            try:
                p = transformers.AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
            except ImportError as e:
                if "orchvision" not in str(e):
                    raise
                raise ImportError("images need torchvision: pip install torchvision") from e
            p.tokenizer = self.tokenizer
            self._processor = p
        return p

    # ------------------------------------------------------------------ tokens

    def _one(self, text: str) -> int | None:
        if text not in self._ids:
            enc = self.tokenizer.encode(text, add_special_tokens=False)
            self._ids[text] = enc[0] if len(enc) == 1 else None
        return self._ids[text]

    def _forms(self, texts) -> list[int]:
        out = []
        for t in texts:
            i = self._one(t)
            if i is not None and i not in out:
                out.append(i)
        return out

    def label_codes(self, labels: list) -> list[tuple[str, int]]:
        used, out = set(), []

        def take(raw: str) -> bool:
            i = self._one(raw)
            if i is None or i in used:
                return False
            out.append((raw, i))
            used.add(i)
            return True

        for code in option_codes(labels, self.codes):
            if not take(code) and not any(take(raw) for raw in POOL):
                raise ValueError(f"no single-token code left for {len(labels)} options")
        return out

    def groups(self, q) -> list[list[int]]:
        """Token ids per option whose best logit scores it."""
        if q.type == "noul":
            return [self.yes, self.no]
        if q.type == "score":
            out = [self._forms([str(i)]) for i in range(len(q.criteria))]
            if any(not g for g in out):
                raise ValueError(f"a score of {len(q.criteria)} levels needs single-token digits")
            return out
        return [[tid] + [i for i in self._forms([f" {code}"]) if i != tid] for code, tid in self.label_codes(list(q.criteria))]

    # ------------------------------------------------------------------ text

    def plain(self, text: str) -> str:
        """LFM3's releases: the text with no special token in it once encoded, a zero-width space after the first
        character of each special token's string (again where a break made a new one); unchanged before LFM3."""
        if not self.lfm3:
            return text
        if self._specials is None:
            tok = self.tokenizer
            names = set(getattr(tok, "all_special_tokens", ()))
            names |= {t.content for t in getattr(tok, "added_tokens_decoder", {}).values() if t.special}
            names = sorted((n for n in names if len(n) > 1 and BREAK not in n), key=len, reverse=True)
            self._specials = re.compile("|".join(map(re.escape, names))) if names else False
        if not self._specials:
            return text
        n = 1
        while n:
            text, n = self._specials.subn(lambda m: m[0][0] + BREAK + m[0][1:], text)
        return text

    def state_block(self, state) -> str:
        if isinstance(state, str):
            return f"{state}\n\n"
        return json.dumps(state, ensure_ascii=False, indent=2) + "\n\n"

    @staticmethod
    def spoken(q) -> str | None:
        """A spoken question's clip (a data URL or base64 WAV), or None."""
        said = getattr(q, "instructions", None)
        if isinstance(said, dict) and said.get("type") == "audio":
            if not isinstance(said.get("data"), str):
                raise ValueError('a spoken question\'s instructions are {"type": "audio", "data": <base64 WAV>}')
            return said["data"]
        return None

    def question_block(self, q) -> str:
        instructions = SPOKEN if self.spoken(q) is not None else getattr(q, "instructions", None) or ""
        if q.type == "choice":
            labels = list(q.criteria)
            lines = []
            for (code, _), lab in zip(self.label_codes(labels), labels):
                desc = q.criteria[lab]
                lines.append(f"{code} {desc or str(lab).replace('_', ' ')}")
            return f"{instructions}\n\nOptions:\n" + "\n".join(lines) + "\n\nReply with the option code only."
        if q.type == "noul":
            crit = _given(q.criteria)
            extra = f"\nYes: {crit.get('true')}\nNo: {crit.get('false')}" if crit else ""
            return f"{instructions}{extra}\n\nReply with yes or no only."
        legend = "\n".join(f"{i} {name}" for i, name in enumerate(q.criteria))
        return f"{instructions}\n\n{legend}\n\nReply with a single digit 0-{len(q.criteria) - 1} only."

    def prefix_text(self, state, images: str = "") -> str:
        body = "" if state is None else f"{self.plain(self.state_block(state))}\nQUESTION:\n"
        return f"{self.bos}{IM_START}user\n{images}{body}"

    def suffix_text(self, q, voice: str = "") -> str:
        """The question's text up to its answer slot; `voice`, a spoken question's markup in place of its text."""
        text = f"{self.plain(self.question_block(q))}{IM_END}\n{IM_START}assistant\n{self.lead}"
        return text.replace(SPOKEN, voice) if voice else text

    def image_markup(self, n: int) -> str:
        msgs = [{"role": "user", "content": [*([{"type": "image"}] * n), {"type": "text", "text": "\x00"}]}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)
        head = f"{IM_START}user\n"
        return text[text.index(head) + len(head): text.index("\x00")]

    # ------------------------------------------------------------------ plan

    def load_heads(self, backbone) -> dict[str, Any]:
        from flide import settings

        if settings.batch_invariant:
            raise ValueError("the d1 family does not run with --batch-invariant yet")
        weight, bias = backbone.output_head()
        if bias is not None or not hasattr(weight, "index_select"):   # finish reads the rows it needs
            raise ValueError("d1: an output head with a bias or an adapter is not supported")
        self._head = _Hidden(weight)
        return {HEAD: self._head}

    def plan(self, request: SystemOneRequest, **_) -> Plan:
        qs = list(request.questions.items())
        if not qs:
            raise ValueError("no questions")
        from .reads import is_typed

        typed = any(is_typed(q) for _, q in qs)
        if typed and "text" not in self.question_types:
            raise ValueError("this checkpoint answers noul, choice and score questions only")
        if typed and not self.typed_package:
            raise ValueError(TYPED_PACKAGE)
        groups = [None if is_typed(q) else self.groups(q) for _, q in qs]
        refs = getattr(request, "images", None) or []
        clips = getattr(request, "audio", None) or []
        if not isinstance(clips, list):
            raise ValueError("audio: a list of clips, each a data URL or base64 string of a WAV file")
        said = [self.spoken(q) for _, q in qs]
        if (clips or any(v is not None for v in said)) and not self.hears:
            raise ValueError("this checkpoint takes no audio")
        state = request.state
        enc = lambda s: self.tokenizer.encode(s, add_special_tokens=False)
        vision = None
        if typed:
            from .reads import check

            check(self, qs, len(refs))
        if self.set_size:   # "set": the state and up to set_size questions one sequence, every one read at its end
            media, pictures = "", {}
            if refs:   # LFM3-VL: the pictures head the state of every sequence, as its processor writes them
                import torch

                from flide.formats.next_token import NextToken

                pics = [lfm3_picture(self._cap(NextToken._open(r)), self.vision_settings) for r in refs]
                media = "".join(f"{VISION_START}{IMAGE * n}{VISION_END}" for _, _, n in pics)
                pictures = {"pixel_values": torch.cat([p for p, _, _ in pics]),
                            "image_grid_thw": torch.cat([g for _, g, _ in pics])}
            heard = [self.clip(c) for c in clips]   # LFM3-Omni: the clips after the pictures
            media += "".join(self.audio_markup(n) for _, n in heard)
            voices = [None if v is None else self.clip(v) for v in said]
            head = self.prefix_text(state, media)
            if typed:   # each question read at its named slots, a read also at the state positions (reads.py)
                from .reads import set_plan

                seqs, segments, reads, data = set_plan(self, qs, state, head, voices, groups, SPOKEN, HEAD)
            else:
                suffixes = [self.suffix_text(q, "" if v is None else self.audio_markup(v[1]))
                            for (_, q), v in zip(qs, voices)]
                header = "" if state is None else "QUESTION:\n"   # the release's question_header
                seqs, segments, reads = [], [], []
                for k in range(0, len(qs), self.set_size):
                    group = suffixes[k: k + self.set_size]
                    ids = enc(head + group[0])
                    state_end = len(ids) - len(enc(group[0]))
                    ends = [len(ids)]
                    for sfx in group[1:]:
                        ids = ids + enc(header + sfx)
                        ends.append(len(ids))
                    seqs.append(ids)
                    segments.append((state_end, *ends))
                    reads.append((Read(HEAD, positions=tuple(e - 1 for e in ends)),))
                data = [(name, q.type, groups[k]) for k, (name, q) in enumerate(qs)]
            own = [self.media_inputs(pictures, heard + [v for v in voices[k: k + self.set_size] if v])
                   for k in range(0, len(qs), self.set_size)]
            total = sum(len(x) for x in seqs)
            if total > self.max_request_tokens:
                raise ValueError(f"request is {total} tokens, limit is {self.max_request_tokens}")
            # a spoken question's clip sits in its own sequence: then each sequence carries its own media
            vision = own if any(voices) else own[0]
            return Plan([], seqs, reads, data, attention="set", segments=segments, vision=vision)
        if clips or any(v is not None for v in said):
            raise ValueError("d1: audio needs attention \"set\"")
        suffixes = [self.suffix_text(q) for _, q in qs]
        if not refs:
            prefix = enc(self.prefix_text(state))
            if len(qs) == 1:   # the release reads a lone question as one row, tokenized whole
                whole = enc(self.prefix_text(state) + suffixes[0])
                cut = 0
                while cut < min(len(prefix), len(whole) - 1) and prefix[cut] == whole[cut]:
                    cut += 1
                prefix, branches = whole[:cut], [whole[cut:]]
            else:
                branches = [enc(s) for s in suffixes]
        else:
            from flide.formats.next_token import NextToken

            pics = [self._cap(NextToken._open(r)) for r in refs]
            head = self.prefix_text(state, self.image_markup(len(pics)))
            text = head + suffixes[0] if len(qs) == 1 else head
            out = self.processor(text=[text], images=[pics], return_tensors="pt", add_special_tokens=False)
            if "pixel_attention_mask" in out:   # the release cuts the padding patches every picture is given
                n = int(out["pixel_attention_mask"].sum(1).max())
                out["pixel_values"] = out["pixel_values"][:, :n]
                out["pixel_attention_mask"] = out["pixel_attention_mask"][:, :n]
            ids = out["input_ids"][0].tolist()
            vision = {k: out[k] for k in ("pixel_values", "spatial_shapes", "pixel_attention_mask") if k in out}
            if len(qs) == 1:
                last = max(i for i, t in enumerate(ids) if t == self.processor.image_token_id)
                cut = max(last + 1, len(ids) - len(enc(suffixes[0])))
                prefix, branches = ids[:cut], [ids[cut:]]
            else:
                prefix, branches = ids, [enc(s) for s in suffixes]
        total = len(prefix) + sum(len(b) for b in branches)
        if total > self.max_request_tokens:
            raise ValueError(f"request is {total} tokens, limit is {self.max_request_tokens}")
        data = [(name, q.type, groups[k]) for k, (name, q) in enumerate(qs)]
        return Plan(prefix, branches, (Read(HEAD),), data, vision=vision)

    def _cap(self, image):
        """A picture downscaled to at most the checkpoint's pixel budget, bicubic, as the release's media.cap_pixels."""
        image = image.convert("RGB") if hasattr(image, "convert") else image
        w, h = image.size
        if w * h <= self.max_pixels:
            return image
        from PIL import Image

        s = math.sqrt(self.max_pixels / (w * h))
        return image.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.BICUBIC)

    def clip(self, ref: str):
        """A clip's log-mel features [mels, frames] and its tokens, as the release's processor reads it."""
        wave, rate = read_wav(ref)
        s = self.audio_settings
        return lfm3_audio(resampled(wave, rate, s["sampling_rate"]), s, self._mel)

    @staticmethod
    def audio_markup(n: int) -> str:
        return f"{VISION_START}{AUDIO * n}{VISION_END}"

    def media_inputs(self, pictures: dict, clips: list) -> dict | None:
        """One sequence's media inputs: the pictures', and its clips' features right-padded to the longest with their
        frame mask, as the release joins them; None without any."""
        out = dict(pictures)
        if clips:
            import torch

            frames = max(f.shape[-1] for f, _ in clips)
            x = torch.full((len(clips), clips[0][0].shape[0], frames), float(self.audio_settings["padding_value"]))
            m = torch.zeros((len(clips), frames), dtype=torch.long)
            for i, (f, _) in enumerate(clips):
                x[i, :, : f.shape[-1]] = f
                m[i, : f.shape[-1]] = 1
            out.update(input_features=x, feature_attention_mask=m)
        return out or None

    @property
    def audio_settings(self) -> dict:
        """The feature extractor's settings from processor_config.json (LFM3-Omni), and its mel filters."""
        s = getattr(self, "_audio_settings", None)
        if s is None:
            import torch
            from transformers.audio_utils import mel_filter_bank

            p = Path(self.model_dir) / "processor_config.json"
            raw = json.loads(p.read_text()).get("feature_extractor", {}) if p.is_file() else {}
            s = {**LFM3_AUDIO, **{k: raw[k] for k in LFM3_AUDIO if k in raw}}
            if s["feature_extractor_type"] != "Lfm3OmniFeatureExtractor":
                raise ValueError(f"d1: feature extractor {s['feature_extractor_type']}")
            self._mel = torch.from_numpy(mel_filter_bank(
                num_frequency_bins=s["n_fft"] // 2 + 1, num_mel_filters=s["feature_size"], min_frequency=0.0,
                max_frequency=s["sampling_rate"] / 2, sampling_rate=s["sampling_rate"], norm="slaney",
                mel_scale="slaney"))
            self._audio_settings = s
        return s

    @property
    def vision_settings(self) -> dict:
        """The picture processor's settings from processor_config.json (LFM3-VL)."""
        s = getattr(self, "_vision_settings", None)
        if s is None:
            p = Path(self.model_dir) / "processor_config.json"
            raw = json.loads(p.read_text()).get("image_processor", {}) if p.is_file() else {}
            s = {**LFM3_PICTURES, **{k: raw[k] for k in LFM3_PICTURES if k in raw}}
            if s["image_processor_type"] != "Lfm3VlImageProcessor" or s["resample"] != 3:
                raise ValueError(f"d1: picture processor {s['image_processor_type']} with resample {s['resample']}")
            self._vision_settings = s
        return s

    def finish(self, request: SystemOneRequest, plan: Plan, outputs, **_):
        import torch

        from .reads import TypedData, answers as typed_answers

        if isinstance(plan.data, TypedData):
            usage = Usage(input_tokens=plan.tokens, output_tokens=0)
            return (SystemOneResponse(model="", answers=typed_answers(self, request, plan, outputs), usage=usage),
                    {"format": "d1", "tokens": plan.tokens})
        flat = sorted({i for _, _, gs in plan.data for g in gs for i in g})
        at = {t: k for k, t in enumerate(flat)}
        if plan.attention == "set":   # every sequence's read rows, in question order
            h = torch.cat([out[0] for out in outputs]).float()
        else:
            h = torch.stack([out[0][0] for out in outputs]).float()
        w = self._head.weight.index_select(0, torch.tensor(flat, device=h.device)).float()
        picked = (h @ w.T).tolist()
        answers = {}
        for (name, kind, gs), logits in zip(plan.data, picked):
            answers[name] = self._answer(request.questions[name], kind, [max(logits[at[i]] for i in g) for g in gs])
        usage = Usage(input_tokens=plan.tokens, output_tokens=0)
        return SystemOneResponse(model="", answers=answers, usage=usage), {"format": "d1", "tokens": plan.tokens}


    def _answer(self, q, kind: str, scores: list[float]):
        """A noul, choice or score answer from each option's best logit."""
        if self.temperature != 1.0:
            scores = [x / self.temperature for x in scores]
        m = max(scores)
        w = [math.exp(s - m) for s in scores]
        z = sum(w)
        probs = [x / z for x in w]
        if kind == "noul":
            return make_noul(probs[0])
        if kind == "choice":
            return make_choice([str(k) for k in q.criteria], probs)
        if self.lfm3:   # its release answers a score's median level: the first whose cumulative probability is 1/2
            mass, level = 0.0, len(probs) - 1
            for i, x in enumerate(probs):
                mass += x
                if mass >= 0.5:
                    level = i
                    break
            return make_score(list(q.criteria), probs).model_copy(update={"score": float(level)})
        return make_score(list(q.criteria), probs)


from . import omni  # noqa: E402,F401  (d1-omni-600M: a family and a backbone of its own)

# SPDX-License-Identifier: Apache-2.0
