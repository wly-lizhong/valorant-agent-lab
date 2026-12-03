import copy
import pytest
from valorant_lab.sequence import coverage_runtime


def test_actual_build_identity_change_cannot_reuse_comparison(monkeypatch,tmp_path):
    actual={"tools":{"godot":{"sha256":"godot-v1"}},"project_files":{"CaValAim.dll":"dll-v1"}}
    monkeypatch.setattr(coverage_runtime,"capture_runtime",lambda root:copy.deepcopy(actual))
    frozen=coverage_runtime.verify_runtime(tmp_path)
    assert coverage_runtime.verify_runtime(tmp_path,frozen)==frozen
    actual["project_files"]["CaValAim.dll"]="dll-v2"
    with pytest.raises(ValueError,match="runtime|identity changed"):
        coverage_runtime.verify_runtime(tmp_path,frozen)
