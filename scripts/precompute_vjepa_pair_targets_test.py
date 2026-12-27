import json
from unittest import mock

import pytest

from scripts import precompute_vjepa_pair_targets as precompute


def test_interrupted_manifest_write_can_be_retried(tmp_path):
    contract = {"future_offset": 31}
    with (
        mock.patch.object(json, "dump", side_effect=OSError("interrupted")),
        pytest.raises(OSError, match="interrupted"),
    ):
        precompute.ensure_contract(tmp_path, contract)

    assert not (tmp_path / "manifest.json").exists()
    precompute.ensure_contract(tmp_path, contract)
    assert precompute.read_json(tmp_path / "manifest.json") == contract


def test_workers_validate_the_first_manifest(tmp_path):
    contract = {"future_offset": 31}
    precompute.ensure_contract(tmp_path, contract)
    precompute.ensure_contract(tmp_path, contract)
    with pytest.raises(RuntimeError, match="Output contract differs"):
        precompute.ensure_contract(tmp_path, {"future_offset": 50})

    assert precompute.read_json(tmp_path / "manifest.json") == contract
