"""LoRA adapters (peft format): a model directory that holds an adapter and no checkpoint of its own runs from its base
checkpoint with the adapter beside the weights, unmerged as peft runs it: each projection keeps its 16-bit weight and
adds x A^T (scaling B)^T (`attach`; the fused decoders read it through `attached`, every other path through a forward
hook), so the answers carry no rounding of a merged weight. A family whose release serves its adapters merged
(Format.merge_lora) gets them merged as the weights are read: W + scaling B A in float32, rounded once, as peft's
merge_and_unload over a float32 product. modules_to_save replace their module's tensors and an embedding's LoRA is
merged into its table as they are read. It serves as the full model it stands for, on every path, with the kernel
bundles as they are.

`view` makes the directory the engine loads: links to the base checkpoint's files, the adapter's own files over them
(tokenizer, chat template, decision configuration, readout heads), the adapter itself under lora/. It sits under
FLIDE_CACHE (~/.cache/flide) by the adapter's Hub name (models--org--name), so configurations matched by
repository still find it. `Adapter` is what the loader reads.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from . import settings

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
SUB = "lora"
_PREFIXES = ("base_model.model.",)
_ROOTS = ("model.language_model.", "language_model.model.", "language_model.", "model.")


def _peft(d: Path) -> bool:
    return (d / CONFIG).is_file() and (d / WEIGHTS).is_file()


def adapter_dir(model_dir: str) -> Path | None:
    """The peft adapter of a directory without a checkpoint of its own: at its top, or in its one subdirectory that
    holds one (a release that keeps its own files beside it)."""
    d = Path(model_dir)
    if (d / "config.json").is_file():
        return None
    if (d / CONFIG).is_file():
        return d
    subs = [s for s in d.iterdir() if s.is_dir() and _peft(s)] if d.is_dir() else []
    return subs[0] if len(subs) == 1 else None


def is_adapter(model_dir: str) -> bool:
    return adapter_dir(model_dir) is not None


def _hub_name(d: Path) -> str:
    for p in [d, *d.parents]:
        if p.name.startswith("models--"):
            return p.name
    return d.name


def view(model_dir: str, resolve) -> str:
    """The directory an adapter runs from (made once); `resolve` turns the adapter's base model into a local directory."""
    src = Path(model_dir).resolve()
    peft = adapter_dir(str(src)).resolve()
    cfg = json.loads((peft / CONFIG).read_text())
    if not (peft / WEIGHTS).is_file():
        raise FileNotFoundError(f"{peft}: {CONFIG} without {WEIGHTS}")
    if not cfg.get("base_model_name_or_path"):
        raise ValueError(f"{peft}: {CONFIG} names no base model (base_model_name_or_path)")
    base = Path(resolve(cfg["base_model_name_or_path"])).resolve()
    files = {f.name: f for f in base.iterdir() if f.name not in (CONFIG, SUB)}
    files.update({f.name: f for f in src.iterdir() if f.name not in (CONFIG, WEIGHTS, SUB) and not f.name.startswith(".")})
    files.update({f"{SUB}/{name}": peft / name for name in (CONFIG, WEIGHTS)})
    return str(settings.linked(SUB, _hub_name(src), files=files))


def canonical(key: str) -> str:
    """A tensor name with the wrapper and the language model's own prefix taken off: layers.N...., embed_tokens...,
    lm_head...; adapters trained on a text model and on its multimodal wrapper name the same weight alike."""
    for p in _PREFIXES:
        if key.startswith(p):
            key = key[len(p):]
    key = key.replace(".modules_to_save.default", "").replace(".original_module", "").replace(".base_layer", "")
    for p in _ROOTS:
        if key.startswith(p):
            return key[len(p):]
    return key


class Adapter:
    """The adapter of a loaded directory: `apply(checkpoint key, tensor)` returns the tensor the model holds (a
    projection's own weight, a module saved whole, an embedding with its LoRA merged); `attach(model)` gives the
    projections their LoRA; `check()` raises if a part of the adapter found no tensor or module of the checkpoint."""

    def __init__(self, model_dir: str, device, merge: bool = False):
        d = Path(model_dir) / SUB
        cfg = json.loads((d / CONFIG).read_text())
        if cfg.get("use_dora") or cfg.get("fan_in_fan_out") or cfg.get("lora_bias"):
            raise NotImplementedError(f"{d / CONFIG}: DoRA, fan_in_fan_out and LoRA biases are not supported")
        self.alpha = float(cfg.get("lora_alpha", 8))
        self.patterns = dict(cfg.get("alpha_pattern") or {})
        self.r = cfg.get("r")   # the rank the scaling divides by, as peft and vLLM take it (not the tensors' rank)
        self.rank_patterns = dict(cfg.get("rank_pattern") or {})
        self.rslora = bool(cfg.get("use_rslora"))
        parts: dict[str, dict] = {}
        self.full = {}
        with safe_open(str(d / WEIGHTS), framework="pt", device=str(device)) as f:
            for key in f.keys():
                name = canonical(key)
                m = re.match(r"(.+)\.(lora_A|lora_B)(?:\.default)?\.weight$", name) or \
                    re.match(r"(.+)\.(lora_embedding_A|lora_embedding_B)(?:\.default)?$", name)
                if m:
                    parts.setdefault(m.group(1), {})[m.group(2)] = f.get_tensor(key)
                else:
                    self.full[name] = f.get_tensor(key)
        self.pairs = {}
        for module, p in parts.items():
            if set(p) == {"lora_A", "lora_B"}:
                self.pairs[module + ".weight"] = (p["lora_A"], p["lora_B"], False)
            elif set(p) == {"lora_embedding_A", "lora_embedding_B"}:
                self.pairs[module + ".weight"] = (p["lora_embedding_A"], p["lora_embedding_B"], True)
            else:
                raise ValueError(f"{d / WEIGHTS}: {module} has {sorted(p)}")
        self.merge = merge
        self.applied = set()
        self.attached = set()
        self.embedding = None   # the table before an embedding LoRA: peft leaves a tied output head on it

    @classmethod
    def of(cls, pairs: dict[str, tuple], scale: float = 1.0) -> "Adapter":
        """An adapter from tensors a family read from files of its own: each projection's weight name (as `canonical`
        gives it) with its A [r, in] and B [out, r], the product times `scale`."""
        it = object.__new__(cls)
        it.alpha, it.r, it.rslora = scale, 1, False
        it.patterns, it.rank_patterns, it.full = {}, {}, {}
        it.pairs = {name: (A, B, False) for name, (A, B) in pairs.items()}
        it.merge, it.applied, it.attached, it.embedding = False, set(), set(), None
        return it

    def _scaling(self, name: str, r: int) -> float:
        """alpha / r of the adapter's configuration (its patterns first); `r`, the tensors' rank, when it names none. A
        converted adapter may hold LoRAs of lower rank than its r under one alpha: they keep that alpha / r."""
        alpha = next((float(a) for pat, a in self.patterns.items() if re.search(pat, name)), self.alpha)
        r = next((int(x) for pat, x in self.rank_patterns.items() if re.search(pat, name)),
                 int(self.r) if self.r else r)
        return alpha / (r ** 0.5 if self.rslora else r)

    def __len__(self) -> int:
        return len(self.pairs) + len(self.full)

    def changes(self, key: str) -> bool:
        """Whether `apply` changes this checkpoint tensor: a module saved whole, a merged LoRA, an embedding's LoRA."""
        name = canonical(key)
        return name in self.full or (name in self.pairs and (self.merge or self.pairs[name][2]))

    def apply(self, key: str, t):
        name = canonical(key)
        if name in self.full:   # a module saved whole (or an embedding's own table), then any LoRA on top of it
            new = self.full[name]
            if tuple(new.shape) != tuple(t.shape):
                raise ValueError(f"adapter {name}: shape {tuple(new.shape)}, checkpoint {tuple(t.shape)}")
            self.applied.add(name)
            t = new.to(device=t.device, dtype=t.dtype)
        if name in self.pairs:
            A, B, embedding = self.pairs[name]
            if not embedding:   # a projection keeps its weight; its LoRA runs beside it (attach), or merges into it
                if (B.shape[0], A.shape[1]) != tuple(t.shape):
                    raise ValueError(f"adapter {name}: B A {(B.shape[0], A.shape[1])}, checkpoint {tuple(t.shape)}")
                self.applied.add(name)
                if not self.merge:
                    return t
                delta = (B.float() @ A.float()).to(t.device) * self._scaling(name, A.shape[0])
                return (t.float() + delta).to(t.dtype)
            delta = (B.float() @ A.float()).T   # lora_embedding_A [r, vocab], lora_embedding_B [dim, r]: [vocab, dim]
            self.embedding = t.clone()
            if tuple(delta.shape) != tuple(t.shape):
                raise ValueError(f"adapter {name}: delta {tuple(delta.shape)}, checkpoint {tuple(t.shape)}")
            self.applied.add(name)
            return (t.float() + self._scaling(name, A.shape[0]) * delta.to(t.device)).to(t.dtype)
        return t

    def attach(self, model) -> None:
        """Every projection with a LoRA gets `lora` = (A [r, in], scaling B [out, r]) in its weight's dtype, and a
        forward hook that adds x A^T B^T when the module itself runs. An output head tied to the embedding has no tensor
        of its own in the checkpoint; its LoRA is checked against the module here."""
        for mname, mod in model.named_modules():
            name = canonical(mname + ".weight")
            if name in self.pairs and not self.pairs[name][2] and not self.merge and isinstance(mod, torch.nn.Linear):
                A, B, _ = self.pairs[name]
                if name not in self.applied and (B.shape[0], A.shape[1]) != tuple(mod.weight.shape):
                    raise ValueError(f"adapter {name}: B A {(B.shape[0], A.shape[1])}, model {tuple(mod.weight.shape)}")
                dt = mod.weight.dtype
                mod.lora = (A.to(dt), (B.float() * self._scaling(name, A.shape[0])).to(dt))
                mod.register_forward_hook(_hook)
                self.attached.add(name)

    def check(self) -> None:
        missed = sorted((set(self.pairs) | set(self.full)) - self.applied - self.attached)
        if missed:
            raise ValueError(f"{len(missed)} adapter tensors found no checkpoint tensor, e.g. {missed[:4]}")
        loose = sorted(k for k, p in self.pairs.items() if not p[2] and not self.merge and k not in self.attached)
        if loose:
            raise ValueError(f"{len(loose)} adapter projections found no linear module, e.g. {loose[:4]}")


class HeadRows:
    """An output head whose LoRA stays unmerged, as the families' heads read it: the rows of the token ids they select
    (`index_select`), merged in float32 (W[ids] + scaling B[ids] A); never the whole vocabulary."""

    def __init__(self, weight, lora):
        self.weight = weight
        self.A, self.B = lora
        self.device = weight.device

    def detach(self) -> "HeadRows":
        return self

    def index_select(self, dim: int, idx):
        if dim != 0:
            raise ValueError("an output head is read by rows")
        return self.weight.index_select(0, idx).float() + self.B.index_select(0, idx).float() @ self.A.float()


def output_head(head):
    """(weight, bias) of an output head module; its weight as HeadRows when the adapter gave it a LoRA. Among several
    adapters (`Slots`) a family reads its head with its own in the slots, and keeps that one's rows whatever runs later."""
    lr = getattr(head, "lora", None)
    if lr is not None and hasattr(head, "lora_switch"):   # a slot adapters take turns in: what runs now, for good; the
        # base model may run with the last one still in it, switched off (`Slots.leave_out`)
        lr = tuple(t.clone() for t in lr) if head.lora_switch.on and lr[1].any() else None
    return (head.weight if lr is None else HeadRows(head.weight, lr)), getattr(head, "bias", None)


def _hook(mod, args, out):
    if not getattr(mod, "lora_switch", _ON).on:
        return out
    A, B = mod.lora
    x = args[0]
    return out + torch.nn.functional.linear(torch.nn.functional.linear(x, A.to(x.dtype)), B.to(x.dtype))


class Switch:
    """Whether the low-rank products of a Union's slots run. The base model's rounds have it off (`Slots.leave_out`): each
    projection then gives its weight's own product, the same numbers as with zeros added to it, for less work."""

    on = True


_ON = Switch()   # of a LoRA that is always there


class LowRank:
    """A projection weight (a tensor or an Fp8Weight; the merged weight of projections that read the same input, their
    rows in order) with their LoRA left unmerged, called as its matrix product: x W^T + (x A^T) B^T. A stacks their A
    [sum r, in]; B holds each one's scaled B at its own rows and columns [out, sum r]. Outside the batch-invariant
    mode the LoRA product is accumulated in place onto the weight's, in float32, rounded once. While `switch` is off the
    weight's product is all there is."""

    def __init__(self, base, A: torch.Tensor, B: torch.Tensor, switch: Switch = _ON):
        self.base, self.A, self.B, self.switch = base, A, B, switch
        self.shape = tuple(base.shape)

    def __call__(self, x: torch.Tensor, prod=None) -> torch.Tensor:
        from .kernels.fp8 import mm

        if not self.switch.on:
            return (prod or mm)(x, self.base)
        if prod is not None or settings.batch_invariant:
            p = prod or mm
            return p(x, self.base).add_(p(p(x, self.A), self.B))
        return mm(x, self.base).addmm_(mm(x, self.A), self.B.T)

    def into(self, x: torch.Tensor, out: torch.Tensor) -> None:
        from .kernels.fp8 import mm, mm_into

        mm_into(x, self.base, out)
        if not self.switch.on:
            return
        if settings.batch_invariant:
            out.add_(mm(mm(x, self.A), self.B))
        else:
            out.addmm_(mm(x, self.A), self.B.T)

    def __getitem__(self, rows):
        return LowRank(self.base[rows], self.A, self.B[rows], self.switch)

    def split(self, n: int):
        top, rest = (self.base[:n], self.base[n:]) if isinstance(self.base, torch.Tensor) else self.base.split(n)
        return LowRank(top, self.A, self.B[:n], self.switch), LowRank(rest, self.A, self.B[n:], self.switch)

    def with_base(self, base) -> "LowRank":
        return LowRank(base, self.A, self.B, self.switch)


def attached(base, mods):
    """`base`, the weight of `mods` (one projection, or several merged by rows in this order), as a LowRank when any of
    them carries a LoRA; else `base` itself. The modules' `lora` become views of the stacked A and B."""
    if base is None or not any(getattr(m, "lora", None) is not None for m in mods):
        return base
    loras = [m.lora for m in mods if getattr(m, "lora", None) is not None]
    A = torch.cat([a for a, _ in loras])
    out = sum(m.weight.shape[0] for m in mods)
    if out != base.shape[0]:
        raise ValueError(f"LoRA rows {out} against a weight of {base.shape[0]}")
    B = torch.zeros(out, A.shape[0], device=A.device, dtype=A.dtype)
    r0 = c0 = 0
    for m in mods:
        n = m.weight.shape[0]
        if getattr(m, "lora", None) is not None:
            a, b = m.lora
            B[r0: r0 + n, c0: c0 + a.shape[0]] = b
            m.lora = (A[c0: c0 + a.shape[0]], B[r0: r0 + n, c0: c0 + a.shape[0]])
            if hasattr(m, "lora_stacks"):   # serving several adapters: every stack the slot lives in (Slots.use)
                m.lora_stacks.append(m.lora)
            c0 += a.shape[0]
        r0 += n
    return LowRank(base, A, B, next((m.lora_switch for m in mods if hasattr(m, "lora_switch")), _ON))


def load(model_dir: str, device, merge: bool = False) -> Adapter | Union | None:
    if _serving is not None:   # several adapters on one base: their slots, whatever the directory holds
        return _serving
    return Adapter(model_dir, device, merge) if (Path(model_dir) / SUB / CONFIG).is_file() else None


class Union:
    """The adapters one process serves on a shared base (`serve --lora`): every projection any of them changes gets a
    zero LoRA of the largest rank they give it, attached before the model's modules are fused, so each such
    projection runs its low-rank product and `Slots` copies one adapter's LoRA in at a time. Zero slots leave the
    base model's own numbers (the product adds zeros). An adapter that replaces or merges tensors as they are read (a
    module saved whole, an embedding's LoRA) would change the shared base and is refused."""

    def __init__(self, adapters: dict[str, Adapter]):
        for name, a in adapters.items():
            whole = sorted(a.full)
            table = sorted(k for k, p in a.pairs.items() if p[2])
            if whole or table:
                raise ValueError(f"LoRA adapter {name}: modules saved whole ({', '.join(whole[:3]) or 'none'}) or an "
                                 f"embedding's LoRA ({', '.join(table[:3]) or 'none'}) change the base model itself; "
                                 "serve it alone, without --lora")
        self.adapters = dict(adapters)   # until `Slots` takes them over
        self.shapes: dict[str, tuple[int, int, int]] = {}   # projection: (largest rank, out, in)
        for name, a in adapters.items():
            for k, (A, B, _) in a.pairs.items():
                r, out, inp = self.shapes.get(k, (0, B.shape[0], A.shape[1]))
                if (out, inp) != (B.shape[0], A.shape[1]):
                    raise ValueError(f"LoRA adapter {name}: {k} is {B.shape[0]} x {A.shape[1]}, another adapter's "
                                     f"{out} x {inp}")
                self.shapes[k] = (max(r, A.shape[0]), out, inp)
        self.modules: dict[str, torch.nn.Module] = {}
        self.switch = Switch()
        self.merge = False
        self.embedding = None

    def __len__(self) -> int:
        return len(self.shapes)

    def changes(self, key: str) -> bool:
        return False

    def apply(self, key: str, t):
        return t

    def attach(self, model) -> None:
        """A weight read as float8 or int8 leaves its module's 16-bit weight on the meta device: the slots go on the
        device of the model's other parameters."""
        real = next((p.device for p in model.parameters() if p.device.type != "meta"), None)
        for mname, mod in model.named_modules():
            name = canonical(mname + ".weight")
            if name in self.shapes and isinstance(mod, torch.nn.Linear):
                r, out, inp = self.shapes[name]
                if (out, inp) != tuple(mod.weight.shape):
                    raise ValueError(f"LoRA {name}: {out} x {inp}, model {tuple(mod.weight.shape)}")
                w = mod.weight
                dev = real if w.device.type == "meta" and real is not None else w.device
                mod.lora = (torch.zeros(r, inp, device=dev, dtype=w.dtype),
                            torch.zeros(out, r, device=dev, dtype=w.dtype))
                mod.lora_stacks = []   # its places in the stacks `attached` makes, which take the slot over
                mod.lora_switch = self.switch
                mod.register_forward_hook(_hook)
                self.modules[name] = mod

    def check(self) -> None:
        """Each `load_into` call reads part of a model; `Slots` checks the whole once it is built."""


class Slots:
    """One adapter at a time in the slots of a Union: `use(name)` copies its A and scaled B into each projection's
    slot, in every stack the fused weights hold it in (in place: captured CUDA graphs read the same memory) and
    zeroes what the adapter before left past them; `use(None)`, the base model, zeroes them all, or turns the products
    off (`leave_out`). The engines that share the backbone hold their lock (runtime/engine.Engine) while they queue work,
    so every round runs with the adapter it was queued for (the GPU runs the copies and the rounds in the order they were
    queued)."""

    def __init__(self, union: Union):
        missing = sorted(set(union.shapes) - set(union.modules))
        if missing:
            raise ValueError(f"{len(missing)} LoRA projections found no linear module, e.g. {missing[:4]}")
        self.modules, self.switch = union.modules, union.switch
        self.tensors: dict[str, dict] = {}
        dt = {k: m.lora[0].dtype for k, m in self.modules.items()}
        for name in list(union.adapters):   # taken over one by one, so what was read goes as what is kept comes
            a = union.adapters.pop(name)
            self.tensors[name] = {k: (A.to(dt[k]), (B.float() * a._scaling(k, A.shape[0])).to(dt[k]))
                                  for k, (A, B, _) in a.pairs.items()}
            del a
        self.current: str | None = None   # the adapter that runs
        self.held: str | None = None   # whose tensors the slots hold: they start zero
        self.leaves = False   # whether `use(None)` turns the products off (`leave_out`); else it zeroes the slots
        self._moves: dict[tuple, tuple] = {}

    def names(self) -> list[str]:
        return list(self.tensors)

    def leave_out(self, told=None) -> None:
        """From here on the base model's rounds leave the products out. `told(on)` hears each time they stop and start again,
        for what keeps the two apart (a captured CUDA graph runs what ran at its capture)."""
        self.leaves, self._told = True, told
        self._turn(self.current is not None)

    def _turn(self, on: bool) -> None:
        self.switch.on = on
        if self._told is not None:
            self._told(on)

    @torch.inference_mode()
    def use(self, name: str | None) -> None:
        if name == self.current:
            return
        if name != self.held and (name is not None or not self.leaves):
            stacks = sum(len(m.lora_stacks) for m in self.modules.values())
            copies, clear = self._moves.get((self.held, name, stacks)) or self._moving(name, stacks)
            for to, of in copies:   # a few calls for them all: a call a tensor costs the host milliseconds
                torch._foreach_copy_(to, of)
            if clear:
                torch._foreach_zero_(clear)
            self.held = name
        if self.leaves and self.switch.on != (name is not None):
            self._turn(name is not None)
        self.current = name

    def _moving(self, name: str | None, stacks: int) -> tuple[list, list]:
        """What takes the slots from the adapter they hold to `name`: the parts to write with their tensors (the As,
        whole rows, apart from the Bs, which are not), and those to zero. Kept for the next time."""
        a, b, clear = ([], []), ([], []), []
        new, old = (self.tensors[n] if n is not None else {} for n in (name, self.held))
        for k, mod in self.modules.items():
            r, was = (len(x[k][0]) if k in x else 0 for x in (new, old))
            for A_slot, B_slot in mod.lora_stacks or [mod.lora]:
                if r:
                    a[0].append(A_slot[:r]), a[1].append(new[k][0])
                    b[0].append(B_slot[:, :r]), b[1].append(new[k][1])
                if was > r:
                    clear += [A_slot[r:was], B_slot[:, r:was]]
        self._moves[self.held, name, stacks] = out = [x for x in (a, b) if x[0]], clear
        return out


_serving: Union | None = None


@contextmanager
def serving(union: Union):
    """Models loaded inside get the union's zero slots in place of any adapter of their own (`load`)."""
    global _serving
    _serving = union
    try:
        yield union
    finally:
        _serving = None

# SPDX-License-Identifier: Apache-2.0
