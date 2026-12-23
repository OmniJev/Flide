"""Template images over "fit_pixels" and configurations that extend a shipped one (formats/template.py), on the CPU: an
image over the cap is scaled down within it (aspect kept, LANCZOS) and stored again (PNG as PNG, others as JPEG at
quality 95) before the processor reads it; one at or under the cap opens as it is; "extends" takes the shipped
configuration's keys under the file's own."""
import base64
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from flide.formats.next_token import NextToken
from flide.formats.template import KNOWN, Template, _fit, load_spec


def _url(im, fmt, **kw):
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _image(w, h, mode="RGB", seed=0):
    a = np.random.default_rng(seed).integers(0, 256, (h, w, len(mode)), dtype=np.uint8)
    return Image.fromarray(a, mode)


def _reference(ref, cap):
    """The fit as the checkpoint's own engine does it (WeMM-Decision inference/_images.py), written out."""
    raw = base64.b64decode(ref.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        if w * h <= cap:
            return Image.open(io.BytesIO(raw)).convert("RGB")
        s = (cap / (w * h)) ** 0.5
        w2, h2 = max(1, int(w * s)), max(1, int(h * s))
        while w2 * h2 > cap:
            if w2 >= h2:
                w2 -= 1
            else:
                h2 -= 1
        fmt = "PNG" if im.format == "PNG" else "JPEG"
        out = im.convert("RGBA" if fmt == "PNG" and ("A" in im.mode or "transparency" in im.info) else "RGB")
        out = out.resize((w2, h2), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def test_fit_stays_within_the_cap_and_keeps_the_aspect():
    for w, h, cap in [(2400, 1600, 1638400), (3000, 700, 1638400), (1700, 1100, 1638400), (5, 50000, 4096),
                      (1281, 1280, 1638400)]:
        w2, h2 = _fit(w, h, cap)
        assert w2 * h2 <= cap and w2 >= 1 and h2 >= 1
        assert abs(w2 / h2 - w / h) / (w / h) < 0.05 or min(w2, h2) < 20


def test_a_family_with_pictures_of_its_own_opens_them_as_they_are():
    ref = _url(_image(640, 427), "JPEG", quality=90)   # no "images" in its configuration: GLiDE-27B
    assert np.array_equal(Template._open(SimpleNamespace(images=None), ref), NextToken._open(ref))


def test_images_over_the_cap_open_as_the_release_fits_them():
    fmt = SimpleNamespace(images={"min_pixels": 589824, "max_pixels": 1638400, "fit_pixels": 1638400})
    rgba = _image(1800, 1200, "RGBA", 1)
    cases = [_url(_image(2400, 1600), "JPEG", quality=90), _url(rgba, "PNG"), _url(_image(3000, 700, seed=2), "PNG"),
             _url(_image(2000, 1000, seed=3), "WEBP"), _url(_image(1280, 1280, seed=4), "JPEG"),
             _url(_image(300, 200, seed=5), "PNG")]
    for ref in cases:
        got, want = Template._open(fmt, ref), _reference(ref, 1638400)
        assert got.mode == "RGB" and got.size == want.size
        assert np.array_equal(np.asarray(got), np.asarray(want)), ref[:30]
    for ref in cases[-2:]:   # at or under the cap: as NextToken opens it
        assert np.array_equal(np.asarray(Template._open(fmt, ref)), np.asarray(NextToken._open(ref)))
    plain = SimpleNamespace(images={"min_pixels": 589824, "max_pixels": 1638400})
    assert np.array_equal(np.asarray(Template._open(plain, cases[0])), np.asarray(NextToken._open(cases[0])))


def test_a_configuration_extends_a_shipped_one():
    base = load_spec(KNOWN / "vllm-sr__d3.json")
    for name, own in [("rover00__wemm-decision", {"images"}), ("chiranko__pku-kcl-meteor", {"images",
                                                                                            "max_prompt_tokens"}),
                      ("yabel__stealth-sheep", set())]:
        if not (KNOWN / f"{name}.json").is_file():   # a configuration held back until its model passes its checks
            continue
        spec = load_spec(KNOWN / f"{name}.json")
        assert "extends" not in spec and spec["match"] != base["match"]
        assert {k for k in base if k != "match" and spec[k] != base[k]} == own, name
        if name == "rover00__wemm-decision":
            assert spec["images"]["min_pixels"] == 589824
    assert load_spec(KNOWN / "chiranko__pku-kcl-meteor.json")["images"] is None


if __name__ == "__main__":
    test_fit_stays_within_the_cap_and_keeps_the_aspect()
    test_images_over_the_cap_open_as_the_release_fits_them()
    test_a_configuration_extends_a_shipped_one()
    print("ALL PASS")

# SPDX-License-Identifier: Apache-2.0
