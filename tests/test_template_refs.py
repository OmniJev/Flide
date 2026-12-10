"""A template value "@file#a.b" reads key a.b of that JSON file of the checkpoint; "@file#a.b|v" gives v when the file
or the key is missing or null, and without "|v" a missing one is an error."""
import json

import pytest

from flide.formats.template import _value


def test_a_reference_reads_the_key(tmp_path):
    (tmp_path / "schema_config.json").write_text(json.dumps({"max_length": 8192, "a": {"b": [1, 2]}}))
    assert _value("@schema_config.json#max_length|32768", str(tmp_path)) == 8192
    assert _value("@schema_config.json#a.b", str(tmp_path)) == [1, 2]


def test_a_default_stands_in_for_a_missing_file_or_key(tmp_path):
    assert _value("@schema_config.json#max_length|32768", str(tmp_path)) == 32768
    (tmp_path / "schema_config.json").write_text(json.dumps({"other": 1}))
    assert _value("@schema_config.json#max_length|32768", str(tmp_path)) == 32768
    assert _value("@schema_config.json#other.deeper|null", str(tmp_path)) is None
    (tmp_path / "schema_config.json").write_text(json.dumps({"max_length": None}))
    assert _value("@schema_config.json#max_length|32768", str(tmp_path)) == 32768


def test_without_a_default_a_missing_one_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        _value("@schema_config.json#max_length", str(tmp_path))
    (tmp_path / "schema_config.json").write_text(json.dumps({"other": 1}))
    with pytest.raises(KeyError):
        _value("@schema_config.json#max_length", str(tmp_path))

# SPDX-License-Identifier: Apache-2.0
