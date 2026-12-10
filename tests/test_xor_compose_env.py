"""The Xor family reads the XN_ settings its release's serving/docker-compose.yml gives the front end: a map or a list,
entries without a value (taken from the host at start) left unset, an empty XN_TEMP_JSON as none, without a GPU."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))

from flide_xor import _compose_env  # noqa: E402


def compose(env: str) -> str:
    d = tempfile.mkdtemp()
    (Path(d) / "serving").mkdir()
    (Path(d) / "serving" / "docker-compose.yml").write_text(
        "services:\n  sglang:\n    image: x\n  front:\n    environment:\n" + env)
    return d


class ComposeEnv(unittest.TestCase):
    def test_map(self):
        env = _compose_env(compose('      XN_TWO_ORDER: "1"\n      XN_TEMP_JSON: \'{"choice": 1.95}\'\n'))
        self.assertEqual(env, {"XN_TWO_ORDER": "1", "XN_TEMP_JSON": '{"choice": 1.95}'})

    def test_list_with_an_entry_from_the_host(self):
        env = _compose_env(compose("      - XN_TWO_ORDER=1\n      - XN_PORT\n"))
        self.assertEqual(env, {"XN_TWO_ORDER": "1"})

    def test_map_with_an_entry_from_the_host(self):
        env = _compose_env(compose('      XN_TWO_ORDER: "1"\n      XN_TEMP_JSON:\n'))
        self.assertEqual(env, {"XN_TWO_ORDER": "1"})

    def test_no_file(self):
        self.assertEqual(_compose_env(tempfile.mkdtemp()), {})


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
