"""A request's pictures, clips and sound go where its family reads them. A family that says which fields it reads
(`Format.inputs`) refuses something in any other, whichever way the request comes in: the server in one process or a front
end, alone or in a batch body, `run` over a file, the engine from Python. A family that does not say answers as before.
And a row of benchmarks/bench.py reaches the server with every such field it holds. No GPU, no weights."""
import json
import re
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from flide.api.server import create_app
from flide.formats.answers import make_noul
from flide.formats.base import Format, check_limits
from flide.formats.next_token import NextToken
from flide.formats.schema import INPUTS, MISNAMED, PICTURES, SystemOneRequest, SystemOneResponse, Usage
from flide.runtime import offline
from flide.runtime.engine import Engine
from flide_jdi import JDI
from flide_nemotron import Nemotron
from flide_onejev import OneJev
from flide_searchjev import SearchJev
from flide_thisthat import ThisThat
from flide_vela3 import Vela3
from test_bench import Stub, bench

BODY = {"state": "s", "questions": {"q": {"type": "noul", "instructions": "Is it?"}}}


class Says(Format):
    name = "says"
    inputs = frozenset({"images"})


class Silent(Format):
    name = "silent"


def request(**fields):
    return SystemOneRequest.model_validate({**BODY, **fields})


SHOWN = (*PICTURES, "image", "image_url", "image_urls", "video_url")   # pictures and clips, by whichever name


def refusal(family, **fields):
    with pytest.raises(ValueError) as e:
        check_limits(family, request(**fields))
    return str(e.value)


@pytest.mark.parametrize("field", [*INPUTS, *MISNAMED])
def test_a_field_the_family_does_not_read(field):
    check_limits(Silent, request(**{field: ["x"]}))
    if field in Says.inputs:
        check_limits(Says, request(**{field: ["x"]}))
    else:
        assert refusal(Says, **{field: ["x"]}) == f"{field}: says does not read it" + (
            ", pictures go in `images`" if field in SHOWN else "")


@pytest.mark.parametrize("empty", [None, [], {}, "", False])
def test_an_empty_field_gives_nothing(empty):
    for field in (*INPUTS, *MISNAMED):
        if field not in ("images", "media") or empty in (None, []):   # these two are lists, or the schema refuses them
            check_limits(Says, request(**{field: empty}))


def test_other_fields_pass():
    check_limits(Says, request(user="u1", stream_id="a", image_id="7", media_type="photo", temperature=0))


@pytest.mark.parametrize("family, takes, elsewhere, place", [
    (Vela3, {"images": ["x"]}, "media", ", pictures go in `images`"),
    (OneJev, {"media": [{"type": "image", "data": "x"}]}, "images",
     ", pictures go in `media`, each named in the state (<image:1>)"),
    (Nemotron, {"read_kwargs": {"decision_attention_layout": "accuracy"}}, "images", ""),   # it reads text alone
    (SearchJev, {}, "images", ""),   # as do these two
    (ThisThat, {}, "images", ""),
])
def test_where_each_family_takes_its_pictures(family, takes, elsewhere, place):
    check_limits(family, request(**takes))
    for field in {elsewhere, "image", "video", "audio", "audio_url", "read_kwargs"} - takes.keys():   # sound and options are none
        assert refusal(family, **{field: ["x"]}) == f"{field}: {family.name} does not read it{place if field in SHOWN else ''}"


def test_a_family_speaks_for_itself_alone():
    assert Format.inputs is None and JDI.inputs is None   # the one Vela 3 is made from
    check_limits(JDI, request(media=["x"]))


def test_a_chat_model_of_text_refuses_pictures():
    class Text(NextToken):
        processor = SimpleNamespace(apply_chat_template=None)   # what transformers gives without one: the tokenizer

    with pytest.raises(ValueError, match="images: this model reads text only"):
        Text.__new__(Text)._render("s", "q", 1)


class Answers:
    """An engine that answers every question yes."""

    format, sessions = Says(), None

    def decide(self, req, **_):
        usage = Usage(input_tokens=1, output_tokens=1)
        return SystemOneResponse(model="", answers={q: make_noul(0.9) for q in req.questions}, usage=usage), {}


def test_every_way_in_refuses_alike(monkeypatch):
    wrong, why = {**BODY, "media": ["x"]}, "media: says does not read it, pictures go in `images`"
    error = lambda *loc: {"detail": [{"loc": ["body", *loc], "msg": why, "type": "value_error"}]}   # noqa: E731
    front = SimpleNamespace(format=Says())   # a front end holds the family alone, and plans nothing it refuses
    for app in (create_app(Answers(), model_name="m"), create_app(front, model_name="m", batcher=SimpleNamespace())):
        post = lambda body: TestClient(app).post("/v1/systemone", json=body)   # noqa: B023, E731
        assert (r := post(wrong)).status_code == 422 and r.json() == error()
        assert (r := post({"requests": [BODY, wrong]})).status_code == 422 and r.json() == error("requests", 1)
    one = TestClient(create_app(Answers(), model_name="m"))
    for body in (BODY, {**BODY, "images": ["x"]}, {**BODY, "media": [], "video": None}):
        assert one.post("/v1/systemone", json=body).json()["answers"]["q"]["noul"] == 0.9

    monkeypatch.setattr(offline, "_worker", (Says(), {}))
    assert offline._plan_row(wrong) == ("error", None, why)
    assert offline._plan_row({**BODY, "image": "x"}) == ("error", None, why.replace("media", "image"))
    engine = Engine.__new__(Engine)
    engine.format, engine.backbone, engine.sessions = Says(), None, None
    with pytest.raises(ValueError, match=re.escape(why)):
        engine.decide(request(media=["x"]))


def test_a_benchmark_row_arrives_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    sent = {**BODY, **{field: [field] for field in INPUTS}}
    (tmp_path / "rows.jsonl").write_text(json.dumps({"id": "a", "gold": "yes", **sent}) + "\n")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Stub.got.clear()
    out, _ = bench.send_procs(f"http://127.0.0.1:{server.server_address[1]}", bench.load_rows(tmp_path / "rows.jsonl", 0),
                              clients=1, model=None, timeout=30, procs=1)
    server.shutdown()
    server.server_close()
    assert out[0]["answers"] == {"q": {"noul": 0.75}} and Stub.got == [sent]

# SPDX-License-Identifier: Apache-2.0
