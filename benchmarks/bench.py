"""The speed benchmark behind the README's numbers: rows of questions sent to a server's /v1/systemone (`flide serve`,
`vllm serve`, SGLang), one request at a time and from many clients at once. The rows come from public datasets on
Hugging Face, downloaded at fixed revisions and checked against their SHA-256:

    race_short.jsonl    RACE-middle test, 256 questions sampled with seed 0 (from 187 passages), one a request
    race_all.jsonl      RACE-middle test, 256 passages sampled with seed 0, all of each passage's questions
    quality_all.jsonl   QuALITY validation, every article with all of its questions in one request
    multirc.jsonl       MultiRC validation, every paragraph with each candidate answer of its questions as a yes or no
                        question, whole questions up to 64 per request

Usage (needs pandas, pyarrow, httpx and huggingface_hub: `uv pip install pandas pyarrow httpx huggingface_hub`):

    python benchmarks/bench.py data --out rows
    python benchmarks/bench.py run --url http://localhost:8000 --rows rows/race_short.jsonl --out runs/flide_race \
        --procs 4
    python benchmarks/bench.py compare runs/flide_race.json runs/vllm_race.json

`run` sends the first --warm rows untimed, then every row at each --clients level, each client sending its next
request when the last one returns; --procs spreads a level's clients and rows over that many client processes started
together (one Python process tops out at a few hundred requests a second, so many clients need several). Each
request's state starts with a tag of its own (a first line, or a first key), so no request reuses the cached state of
another or of an earlier level. It writes OUT.json (median and p95 latency, requests per second per level) and
OUT_c<clients>.jsonl (every request's time and answers); a level with failed requests says how many and `run` exits 1.
`compare` prints the first run's speedup over each other run and exits 1 when a run has failed requests or its client
levels differ from the first run's. Any file of rows in this shape works: one JSON object per line with `state` and
`questions` as /v1/systemone takes them, and the pictures, clips or sound that go with them (INPUTS). A row that has
them under another name (MISNAMED) stops the run.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
import random
import statistics
import sys
import time
from pathlib import Path

SOURCES = {   # name: (dataset, revision, file, SHA-256)
    "race": ("ehovy/race", "2fec9fd81f1dc971569a9b729c43f2f0e6436637", "middle/test-00000-of-00001.parquet",
             "4ea3fb86ab6bbf8746dd0eb0ac1961a1fdbd1214d6d5a901c37b0cad5b5c5971"),
    "quality": ("emozilla/quality", "7142df0407e16a99e5cda9188edc7db01e8c151a",
                "data/validation-00000-of-00001-77baeb9538209706.parquet",
                "c797bdff9b8ea6be13dca89dc2926fb01f450c6bfd84e135c226c8f464b9d41d"),
    "multirc": ("aps/super_glue", "3de24cf8022e94f4ee4b9d55a6f539891524d646",
                "multirc/validation-00000-of-00001.parquet",
                "5eb64893afc5af7828b2f3b41d6a4574eb7a82cbb17c86c75842f5f95f679ada"),
}
LETTERS = "ABCD"
# a request's fields besides its state and questions: a copy of flide/formats/schema.py's, as this script runs alone
INPUTS = ("media", "images", "videos", "video", "assets", "audio", "audio_roles", "streaming", "pad_final_chunk",
          "read_kwargs")
# names no model reads, which stop a run: the request would be timed without what they hold (a copy of the same file's)
MISNAMED = ("image", "image_url", "image_urls", "video_url", "audios", "audio_url")


def fetch(name: str):
    """One source's table, from the Hugging Face cache after the first download."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo, rev, file, sha = SOURCES[name]
    path = hf_hub_download(repo, file, repo_type="dataset", revision=rev)
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != sha:
        raise SystemExit(f"{repo}/{file} at {rev} has SHA-256 {got}, expected {sha}")
    return pd.read_parquet(path)


def choice(question, options) -> dict:
    return {"type": "choice", "instructions": question, "criteria": {LETTERS[i]: o for i, o in enumerate(options)}}


def make_rows(out: Path, n: int = 256, seed: int = 0, max_questions: int = 64) -> None:
    out.mkdir(parents=True, exist_ok=True)
    race = fetch("race")
    rng = random.Random(seed)
    with open(out / "race_short.jsonl", "w") as f:
        for i in rng.sample(range(len(race)), n):
            r = race.iloc[i]
            f.write(json.dumps({"id": f"race-{r['example_id']}-{i}", "state": r["article"], "gold": r["answer"],
                                "cut_chars": None, "questions": {"answer": choice(r["question"], list(r["options"]))}})
                    + "\n")

    rng = random.Random(seed)
    groups = list(race.groupby("article", sort=False))
    with open(out / "race_all.jsonl", "w") as f:
        for k in sorted(rng.sample(range(len(groups)), n)):
            article, g = groups[k]
            qs = {f"q{j}": choice(r["question"], list(r["options"])) for j, (_, r) in enumerate(g.iterrows())}
            gold = {f"q{j}": r["answer"] for j, (_, r) in enumerate(g.iterrows())}
            f.write(json.dumps({"id": f"race-{g.iloc[0]['example_id']}", "state": article, "gold": gold,
                                "questions": qs}) + "\n")

    q = fetch("quality")
    with open(out / "quality_all.jsonl", "w") as f:
        for k, (article, g) in enumerate(q.groupby("article", sort=False)):
            qs = {f"q{j}": choice(r["question"], list(r["options"])) for j, (_, r) in enumerate(g.iterrows())}
            gold = {f"q{j}": LETTERS[int(r["answer"])] for j, (_, r) in enumerate(g.iterrows())}
            f.write(json.dumps({"id": f"quality-article-{k}", "state": article, "gold": gold, "questions": qs}) + "\n")

    m = fetch("multirc")
    m["p"] = [i["paragraph"] for i in m["idx"]]
    m["qn"] = [i["question"] for i in m["idx"]]
    with open(out / "multirc.jsonl", "w") as f:
        for p, g in m.groupby("p", sort=True):
            qs, gold = {}, {}
            for _, h in g.groupby("qn", sort=True):
                if len(qs) + len(h) > max_questions:
                    break
                for _, r in h.iterrows():
                    key = f"q{r['idx']['question']}a{r['idx']['answer']}"
                    text = f"{r['question']} Is \"{r['answer']}\" a correct answer?"
                    qs[key] = {"type": "noul", "instructions": text}
                    gold[key] = "yes" if r["label"] == 1 else "no"
            f.write(json.dumps({"id": f"multirc-{p}", "state": g.iloc[0]["paragraph"].strip(), "gold": gold,
                                "questions": qs}) + "\n")

    for name in ("race_short", "race_all", "quality_all", "multirc"):
        rows = [json.loads(x) for x in open(out / f"{name}.jsonl")]
        nq = sorted(len(r["questions"]) for r in rows)
        print(f"{out / name}.jsonl: {len(rows)} rows, {sum(nq)} questions, per row median {nq[len(nq) // 2]}, "
              f"max {nq[-1]}")


def load_rows(path: str, limit: int) -> list[dict]:
    rows = []
    for line in open(path):
        r = json.loads(line)
        if wrong := [k for k in MISNAMED if r.get(k)]:
            raise SystemExit(f"{path}, row {r.get('id') or len(rows)}: no model reads {', '.join(wrong)}. Pictures go in "
                             "`images`, or in `media` for OneJev, and sound in `audio`")
        body = {k: r[k] for k in ("state", "questions", *INPUTS) if r.get(k) is not None}
        rows.append({"id": r.get("id"), "body": body, "gold": r.get("gold")})
        if limit and len(rows) >= limit:
            break
    return rows


def tagged(rows: list[dict], level: str) -> list[dict]:
    """The rows with each state starting with a tag of its own: a first line for a text state, a first key for an
    object, a first item for a list."""
    out = []
    for i, r in enumerate(rows):
        state, tag = r["body"].get("state"), f"{level}.{i}"
        if isinstance(state, str):
            state = f"#{tag}\n{state}"
        elif isinstance(state, dict):
            state = {"request": tag, **state}
        elif isinstance(state, list):
            state = [f"request {tag}", *state]
        out.append({**r, "body": {**r["body"], "state": state}})
    return out


async def send(url: str, rows: list[dict], clients: int, model: str | None, timeout: float,
               ready=None) -> tuple[list, float, float]:
    """Every row once, from `clients` clients that each send their next request when the last one returns; the
    answers and the times (time.time()) the first request went out and the last answer came back. With `ready`, a
    barrier the client processes of send_procs share, the clients start once every process has its connection pool."""
    import httpx

    out: list[dict] = [None] * len(rows)  # type: ignore[list-item]
    nxt = 0
    limits = httpx.Limits(max_connections=clients + 4, max_keepalive_connections=clients + 4)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def worker():
            nonlocal nxt
            while nxt < len(rows):
                i = nxt
                nxt += 1
                body = {**rows[i]["body"], "model": model} if model else rows[i]["body"]
                t = time.perf_counter()
                try:
                    resp = await client.post(url + "/v1/systemone", json=body)
                    ms = (time.perf_counter() - t) * 1000
                    if resp.status_code != 200:
                        out[i] = {"i": i, "ms": ms, "error": f"{resp.status_code}: {resp.text[:200]}"}
                        continue
                    out[i] = {"i": i, "ms": round(ms, 3), "answers": resp.json().get("answers")}
                except Exception as exc:
                    ms = (time.perf_counter() - t) * 1000
                    out[i] = {"i": i, "ms": ms, "error": f"{type(exc).__name__}: {exc}"[:200]}

        if ready is not None:
            ready.wait(timeout=120)
        t0 = time.time()
        await asyncio.gather(*[worker() for _ in range(clients)])
        t1 = time.time()
    return out, t0, t1


def _proc_send(url: str, rows: list[dict], clients: int, model: str | None, timeout: float, ready):
    """One client process of send_procs."""
    return asyncio.run(send(url, rows, clients, model, timeout, ready))


def send_procs(url: str, rows: list[dict], clients: int, model: str | None, timeout: float,
               procs: int) -> tuple[list, float]:
    """send from `procs` client processes that start together once all of them are up, the clients and rows dealt
    out among them; the wall time runs from the first start to the last end."""
    procs = max(1, min(procs, clients))
    if procs == 1:
        out, t0, t1 = asyncio.run(send(url, rows, clients, model, timeout))
        return out, t1 - t0
    shares = [list(range(k, len(rows), procs)) for k in range(procs)]
    conc = [clients // procs + (k < clients % procs) for k in range(procs)]
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(procs) as pool:   # one task a worker: each waits at the barrier
        ready = manager.Barrier(procs)
        res = pool.starmap(_proc_send, [(url, [rows[i] for i in sh], cc, model, timeout, ready)
                                        for sh, cc in zip(shares, conc)])
    out: list[dict] = [None] * len(rows)  # type: ignore[list-item]
    for sh, (part, _, _) in zip(shares, res):
        for local, r in enumerate(part):
            out[sh[local]] = {**r, "i": sh[local]}
    return out, max(r[2] for r in res) - min(r[1] for r in res)


def summary(out: list[dict], wall: float, clients: int) -> dict:
    ok = [r for r in out if "error" not in r]
    ms = sorted(r["ms"] for r in ok)
    return {"clients": clients, "requests": len(out), "ok": len(ok), "errors": len(out) - len(ok),
            "wall_s": round(wall, 2),
            "req_per_s": round(len(ok) / wall, 2) if wall else None,
            "median_ms": round(statistics.median(ms), 1) if ms else None,
            "p95_ms": round(ms[min(len(ms) - 1, int(0.95 * len(ms)))], 1) if ms else None}


def run(a) -> None:
    import httpx

    rows = load_rows(a.rows, a.limit)
    out_prefix = Path(a.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    if a.warm:
        warm = rows[: a.warm] if a.no_tag else tagged(rows[: a.warm], "warm")
        asyncio.run(send(a.url, warm, min(4, a.warm), a.model, a.timeout))
    levels = []
    for k, c in enumerate(a.clients):
        if a.flush:
            resp = httpx.post(a.url + a.flush, timeout=120)
            if resp.status_code != 200:
                raise SystemExit(f"POST {a.flush}: {resp.status_code} {resp.text[:200]}")
        out, wall = send_procs(a.url, rows if a.no_tag else tagged(rows, str(k)), c, a.model, a.timeout, a.procs)
        with open(f"{out_prefix}_c{c}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps({"id": rows[r["i"]]["id"], **r}) + "\n")
        s = summary(out, wall, c)
        errors = [r["error"] for r in out if "error" in r]
        if errors:
            s["first_error"] = errors[0]
        print(json.dumps(s), flush=True)
        if errors:
            print(f"FAILED REQUESTS: {len(errors)} of {len(out)} at {c} clients, the first: {errors[0]}",
                  file=sys.stderr, flush=True)
        levels.append(s)
    with open(f"{out_prefix}.json", "w") as f:
        json.dump({"url": a.url, "rows": a.rows, "n_rows": len(rows), "levels": levels}, f, indent=1)
    if any(lv["errors"] for lv in levels):
        raise SystemExit(1)


def top(a: dict) -> str | None:
    if "noul" in a:
        return "yes" if a["noul"] >= 0.5 else "no"
    p = a.get("probabilities") or {}
    return max(p, key=p.get) if p else None


def compare(paths: list[str]) -> None:
    """Each run's levels side by side, the first run against the others: speedup in median latency (one client) or
    requests per second (more), and the share of questions whose top answer is the same at the first level. Exits 1
    when a level of any run has failed requests (its latencies count the requests that succeeded only) or the runs
    have different client levels."""
    runs = [json.loads(Path(p).read_text()) for p in paths]
    names = [Path(p).stem for p in paths]
    print("| Clients | " + " | ".join(names) + "".join(f" | {names[0]} vs {n}" for n in names[1:]) + " |")
    print("|---|" + "---:|" * (2 * len(names) - 1))
    failed = []
    levels = [[o["clients"] for o in r["levels"]] for r in runs]
    for name, ls in zip(names[1:], levels[1:]):
        if sorted(ls) != sorted(levels[0]):
            failed.append(f"{name} has client levels {ls}, {names[0]} has {levels[0]}")
    for lv in runs[0]["levels"]:
        c = lv["clients"]
        at = [next((o for o in r["levels"] if o["clients"] == c), {}) for r in runs]
        cells, gains = [], []
        for name, o in zip(names, at):
            errs = o.get("errors", o.get("requests", 0) - o.get("ok", 0))
            if errs:
                failed.append(f"{name} at {c} clients: {errs} of {o.get('requests')} requests failed")
            cell = f"{o.get('median_ms')} ms" if c == 1 else f"{o.get('req_per_s')} /s"
            cells.append(cell + (f" ({errs} failed)" if errs else ""))
        first = at[0]
        for o in at[1:]:
            if c == 1 and first.get("median_ms") and o.get("median_ms"):
                gains.append(f"{o['median_ms'] / first['median_ms']:.2f}x")
            elif c > 1 and first.get("req_per_s") and o.get("req_per_s"):
                gains.append(f"{first['req_per_s'] / o['req_per_s']:.2f}x")
            else:
                gains.append("n/a")
        print(f"| {c} | " + " | ".join(cells + gains) + " |")
    first = {}
    c0 = runs[0]["levels"][0]["clients"]
    for j, (name, p) in enumerate(zip(names, paths)):
        answers, f = {}, Path(f"{str(Path(p).with_suffix(''))}_c{c0}.jsonl")
        if not f.is_file():
            failed.append(f"{name}: no {f.name}")
            continue
        for line in open(f):
            r = json.loads(line)
            for q, a in (r.get("answers") or {}).items():
                answers[(r["i"], q)] = top(a)
        if j == 0:
            first = answers
            continue
        both = [k for k in answers if k in first]
        same = sum(answers[k] == first[k] for k in both)
        print(f"{name}: same top answer as {names[0]} on {same} of {len(both)} questions")
    if failed:
        print("FAILED:\n" + "\n".join(failed), file=sys.stderr)
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="download the datasets and write the rows")
    d.add_argument("--out", default="rows")
    r = sub.add_parser("run", help="send rows to a server")
    r.add_argument("--url", default="http://localhost:8000")
    r.add_argument("--rows", required=True)
    r.add_argument("--out", required=True, help="writes OUT.json and OUT_c<clients>.jsonl")
    r.add_argument("--clients", type=int, nargs="+", default=[1, 64])
    r.add_argument("--procs", type=int, default=1, help="client processes sharing each level's clients and rows")
    r.add_argument("--limit", type=int, default=0, help="the first rows only")
    r.add_argument("--warm", type=int, default=16, help="rows sent untimed first")
    r.add_argument("--model", default=None, help="the served model name, for servers that ask for one")
    r.add_argument("--no-tag", action="store_true", help="send the states as they are, untagged")
    r.add_argument("--flush", default=None,
                   help="a path POSTed before each level to empty the server's prefix cache: /flush_cache (Flide, "
                        "SGLang), /reset_prefix_cache (vLLM)")
    r.add_argument("--timeout", type=float, default=600)
    c = sub.add_parser("compare", help="runs side by side")
    c.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "data":
        make_rows(Path(a.out))
    elif a.cmd == "run":
        run(a)
    else:
        compare(a.runs)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
