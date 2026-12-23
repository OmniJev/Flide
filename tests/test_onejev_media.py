"""What the pictures and clips of a OneJev request may be, on the CPU: no larger than `settings.max_media_bytes` however
they come, files of the media root alone, paths and URLs only where the engine takes them, a clip's frame rate a
positive number, and every item named once, in order."""
import base64
import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from PIL import Image

from flide import settings
from flide.formats.base import check_limits
from flide.formats.schema import SystemOneRequest
from flide_onejev import OneJev
from flide_onejev.media import MediaError, check_items, content_parts, load, processor_kwargs, read_image

buf = io.BytesIO()
Image.new("RGB", (8, 8), (1, 2, 3)).save(buf, format="PNG")
PNG = buf.getvalue()
DATA = base64.b64encode(PNG).decode()


@pytest.fixture
def url(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/a.png" else 404)
            self.end_headers()
            self.wfile.write(PNG)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/a.png"
    server.shutdown()
    server.server_close()


def refused(why, fn, *args, **kw):
    with pytest.raises(ValueError, match=why):   # what the server answers with a 422
        fn(*args, **kw)


def test_no_picture_over_the_limit(url, monkeypatch, tmp_path):
    file = tmp_path / "a.png"
    file.write_bytes(PNG)
    ways = [{"data": DATA}, "data:image/png;base64," + DATA, str(file), {"path": str(file)}, url, {"url": url}]
    for ref in ways:
        assert read_image(ref, allow_urls=True) == PNG
    monkeypatch.setattr(settings, "max_media_bytes", len(PNG) - 1)
    for ref in ways:
        refused("larger than", read_image, ref, allow_urls=True)
    refused("larger than", load, [{"type": "video", "frames": [{"data": DATA}]}])


def test_files_of_the_media_root_alone(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "secret.png"
    root.mkdir()
    for file in (root / "a.png", outside):
        file.write_bytes(PNG)
    (root / "link.png").symlink_to(outside)
    assert read_image("a.png", root) == read_image(str(root / "a.png"), root) == PNG
    for ref in ("../secret.png", str(outside), "link.png", {"path": "../secret.png"}, "."):
        refused("outside the media root", read_image, ref, root)
    refused("could not read", read_image, "none.png", root)
    refused("not accepted", read_image, "a.png", root, allow_paths=False)


def test_urls_only_when_allowed(url):
    refused("not fetched", read_image, url)
    refused("not fetched", load, [{"type": "image", "url": url}])
    refused("could not fetch", read_image, url + ".none", allow_urls=True)
    closed = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    closed.server_close()
    refused("could not fetch", read_image, f"http://127.0.0.1:{closed.server_port}/a.png", allow_urls=True, timeout=2)


def test_a_clips_frame_rate():
    def clip(**kw):
        return load([{"type": "video", "frames": [{"data": DATA}] * 2, **kw}])[2][0]

    for fps in (-1.0, float("nan"), float("inf"), "fast"):
        refused("video fps", clip, fps=fps)
    assert clip().fps == clip(fps=None).fps == clip(fps=0).fps == 1.0
    assert clip(fps=4).duration == 0.5


def test_every_item_named_once_in_order():
    image, video = {"type": "image", "data": DATA}, {"type": "video", "frames": [DATA]}
    assert content_parts("a <image:1><video:2>", [image, video]) == [
        {"type": "text", "text": "a "}, {"type": "image"}, {"type": "video"}]
    for text in ("none", "<image:1>", "<video:1><image:2>", "<image:1><image:1><video:2>", "<video:2><image:1>",
                 "<image:1><video:2><image:3>"):
        refused("", content_parts, text, [image, video])
    for media in (["a.png"], [{"type": "audio"}], [{"type": "image"}], [{"type": "video", "frames": []}]):
        refused("media", check_items, media)
    refused("not a readable image", load, [{"type": "image", "data": base64.b64encode(b"text").decode()}])
    assert issubclass(MediaError, ValueError)


def test_a_clip_needs_a_processor_that_caps_its_frames():
    """An older transformers has none: the server names the package (a 500). Pictures go without it, and Gemma's clips."""
    class QwenProcessor:
        video_processor = SimpleNamespace()

    with pytest.raises(ImportError, match="pip install -U transformers"):
        processor_kwargs(QwenProcessor(), [], [["frame"]], ["meta"])
    assert processor_kwargs(QwenProcessor(), ["picture"], [], []) == {"images": ["picture"]}
    assert processor_kwargs(SimpleNamespace(), [], [["frame"]], ["meta"])["videos_kwargs"] == {"do_sample_frames": False}
    QwenProcessor.video_processor.cap_pixels_per_frame = None   # as newer ones declare it
    assert processor_kwargs(QwenProcessor(), [], [["frame"]], ["meta"])["videos_kwargs"]["cap_pixels_per_frame"] is True


def test_pictures_under_the_other_families_field_are_refused():
    ask = lambda images: SystemOneRequest(state="s", questions={"q": {"type": "noul"}}, images=images)   # noqa: E731
    refused("images: .*`media`", check_limits, OneJev, ask([DATA]))

# SPDX-License-Identifier: Apache-2.0
