"""Tests for bot_transfer_kit (Wi-Fi packaging/server + PowerShell Gaming Mode scripts)."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parent
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import wifi_transfer  # noqa: E402


def test_powershell_scripts_parse_cleanly() -> None:
    ps_files = [
        KIT_DIR / "Stop_Bots_For_Gaming.ps1",
        KIT_DIR / "Start_Bots.ps1",
        KIT_DIR / "Toggle_Gaming_Mode.ps1",
        KIT_DIR / "Setup_New_Gaming_PC.ps1",
        KIT_DIR / "Configure_WSL_Training.ps1",
        KIT_DIR / "Train_8B_Local_WSL.ps1",
        KIT_DIR / "_run_lawrence_fg.ps1",
    ]
    check_expr = (
        "$errs = @(); "
        + " ".join(
            f"$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('{p}',[ref]$t,[ref]$e)|Out-Null; "
            "if($e){$errs += $e | ForEach-Object { $_.Message }};"
            for p in ps_files
        )
        + " if($errs){ Write-Error ($errs -join '; '); exit 1 }"
    )
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", check_expr],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_gaming_mode_dry_run_scripts() -> None:
    for script in (
        "Stop_Bots_For_Gaming.ps1",
        "Start_Bots.ps1",
        "Toggle_Gaming_Mode.ps1",
        "Configure_WSL_Training.ps1",
        "Train_8B_Local_WSL.ps1",
    ):
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(KIT_DIR / script), "-DryRun"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} failed: {proc.stderr or proc.stdout}"


def test_collect_and_serve_wifi_transfer_zip(tmp_path: Path) -> None:
    root = tmp_path / "dt"
    (root / "hive_mind" / "__pycache__").mkdir(parents=True)
    (root / "hive_mind" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (root / "hive_mind" / "science_bot.py").write_text("print('hi')\n", encoding="utf-8")
    (root / "hive_mind" / ".env").write_text("HEAVY_MODEL=sciencebot-mk6-8b\n", encoding="utf-8")

    (root / "models").mkdir(parents=True)
    (root / "models" / "sciencebot-mk6-8b.Q4_K_M.gguf").write_bytes(b"mk6")
    (root / "models" / "Modelfile.sciencebot-mk6-8b").write_text("FROM ./sciencebot-mk6-8b.Q4_K_M.gguf\n", encoding="utf-8")
    (root / "models" / "sciencebot-mk5-8b.Q4_K_M.gguf").write_bytes(b"mk5")
    (root / "models" / "Modelfile.sciencebot-mk5-8b").write_text("FROM ./sciencebot-mk5-8b.Q4_K_M.gguf\n", encoding="utf-8")

    (root / "mathwhiz" / "src").mkdir(parents=True)
    (root / "mathwhiz" / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "mathwhiz" / "data" / "finetune").mkdir(parents=True)
    (root / "mathwhiz" / "data" / "finetune" / "big.bin").write_bytes(b"0" * 1024)
    (root / "mathwhiz" / "data" / "math_whiz.db").write_bytes(b"sqlite")

    (root / "bot_transfer_kit").mkdir(parents=True)
    (root / "bot_transfer_kit" / "Toggle_Gaming_Mode.ps1").write_text("# ps\n", encoding="utf-8")

    out_zip = tmp_path / "out" / "BotTransferPackage.zip"
    meta = wifi_transfer.build_transfer_zip(root, out_zip, include_heavy=False, include_models=True)
    assert meta["file_count"] == 7

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert "hive_mind/science_bot.py" in names
    assert "hive_mind/.env" in names
    assert "mathwhiz/data/math_whiz.db" in names
    assert "bot_transfer_kit/Toggle_Gaming_Mode.ps1" in names
    assert "models/sciencebot-mk6-8b.Q4_K_M.gguf" in names
    assert "models/Modelfile.sciencebot-mk6-8b" in names
    assert not any("finetune" in n or "__pycache__" in n or "mk5" in n for n in names)

    setup_txt = (KIT_DIR / "Setup_New_Gaming_PC.ps1").read_text(encoding="utf-8")
    assert "sciencebot-mk6-8b" in setup_txt
    assert "Modelfile.sciencebot-mk5-8b" not in setup_txt

    token = "secret123456"
    srv = wifi_transfer.create_server(out_zip, str(meta["sha256"]), token, host="127.0.0.1", port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_port
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/package.zip", timeout=5)
        assert ei.value.code == 403

        bs = urllib.request.urlopen(f"http://127.0.0.1:{port}/bootstrap.ps1?t={token}", timeout=5).read().decode("utf-8")
        assert str(meta["sha256"]) in bs
        assert f"t={token}" in bs

        zbytes = urllib.request.urlopen(f"http://127.0.0.1:{port}/package.zip?t={token}", timeout=5).read()
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf2:
            assert "hive_mind/science_bot.py" in set(zf2.namelist())
    finally:
        srv.shutdown()
        srv.server_close()
