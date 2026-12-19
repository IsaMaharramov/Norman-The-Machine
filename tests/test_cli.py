import json
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("core", ["point", "axial"])
def test_evaluate_writes_results_on_a_legacy_windows_console(tmp_path, core):
    out = tmp_path / "result.json"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    proc = subprocess.run(
        [sys.executable, "-m", "norman", "evaluate", "--core", core, "--scenarios", "eur_daily",
         "--cycles", "MOC", "--seeds", "0", "--hours", "0.5", "--out", str(out)],
        capture_output=True, env=env, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    data = json.loads(out.read_text())
    assert data["meta"]["core"] == core
    assert len(data["episodes"]) == 1


@pytest.mark.parametrize("core", ["point", "axial"])
def test_evaluate_runs_the_smr_design(tmp_path, core):
    out = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, "-m", "norman", "evaluate", "--design", "SMR", "--core", core, "--scenarios", "eur_daily",
         "--cycles", "MOC", "--seeds", "0", "--hours", "0.5", "--out", str(out)],
        capture_output=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    data = json.loads(out.read_text())
    assert data["meta"]["design"] == "SMR"
    assert data["meta"]["core"] == core
    assert data["episodes"][0]["energy_deficit_mwh"] < 160.0


@pytest.mark.parametrize("command", ["run", "evaluate"])
def test_caoc_asks_for_the_axial_core(command):
    proc = subprocess.run([sys.executable, "-m", "norman", command, "--controller", "caoc", "--hours", "0.5"],
                          capture_output=True, text=True)
    assert proc.returncode == 1
    assert "the caoc controller needs --core axial" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_evaluate_records_the_model_error_and_margin_of_the_shield(tmp_path):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "norman", "evaluate", "--scenarios", "fast_ramp", "--cycles", "MOC",
               "--seeds", "0", "--hours", "0.5", "--shield-margin", "0.005", "--shield-model-error", "0.1"]
    proc = subprocess.run([*command, "--shield", "--out", str(out)], capture_output=True, timeout=600)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    meta = json.loads(out.read_text())["meta"]
    assert (meta["shield_margin"], meta["shield_model_error"]) == (0.005, 0.1)
    proc = subprocess.run(command, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "need --shield" in proc.stderr


def test_version_command():
    proc = subprocess.run([sys.executable, "-m", "norman", "--version"], capture_output=True, text=True)
    assert proc.returncode == 0
    assert proc.stdout.startswith("norman ")
