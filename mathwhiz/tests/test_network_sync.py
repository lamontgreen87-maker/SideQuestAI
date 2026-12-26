"""Tests for safe MathWhiz -> /dt network share sync."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from math_whiz.network_sync import sync_mathwhiz_to_share


def _make_fake_mathwhiz(root: Path) -> None:
    (root / "src" / "math_whiz").mkdir(parents=True)
    (root / "data" / "finetune").mkdir(parents=True)
    (root / "checkpoints").mkdir(parents=True)

    (root / "src" / "math_whiz" / "engine.py").write_text("# engine v2\n", encoding="utf-8")
    (root / "checkpoints" / "active_brain.pt").write_bytes(b"ACTIVE_BRAIN_BYTES")
    (root / "checkpoints" / "brain_1001.pt").write_bytes(b"BRAIN_1001")
    (root / "data" / "finetune" / "train.jsonl").write_text('{"x":1}\n', encoding="utf-8")

    con = sqlite3.connect(root / "data" / "math_whiz.db")
    con.execute("CREATE TABLE problems (id INTEGER PRIMARY KEY, verdict TEXT)")
    con.execute("CREATE TABLE training_traces (id INTEGER PRIMARY KEY)")
    con.execute("CREATE TABLE checkpoints (id INTEGER PRIMARY KEY)")
    con.execute("INSERT INTO problems VALUES (1, 'VERIFIED'), (2, 'UNSOLVED')")
    con.execute("INSERT INTO training_traces VALUES (1), (2), (3)")
    con.execute("INSERT INTO checkpoints VALUES (42)")
    con.commit()
    con.close()


def test_sync_mathwhiz_to_share_mirrors_db_code_and_checkpoints(tmp_path: Path) -> None:
    local_root = tmp_path / "local_mathwhiz"
    share_root = tmp_path / "share_dt" / "mathwhiz"
    _make_fake_mathwhiz(local_root)

    res = sync_mathwhiz_to_share(local_root=local_root, share_dir=share_root)
    assert res["ok"] is True
    assert (share_root / "data" / "math_whiz.db").is_file()
    assert (share_root / "checkpoints" / "active_brain.pt").read_bytes() == b"ACTIVE_BRAIN_BYTES"
    assert (share_root / "src" / "math_whiz" / "engine.py").read_text(encoding="utf-8") == "# engine v2\n"
    assert (share_root / "data" / "finetune" / "train.jsonl").is_file()

    status = json.loads((share_root / "data" / "network_sync_status.json").read_text(encoding="utf-8"))
    assert status["db_summary"]["problems_verified"] == 1
    assert status["db_summary"]["latest_checkpoint_id"] == 42

    # Second run with no changes should skip unchanged code/checkpoints cleanly
    res2 = sync_mathwhiz_to_share(local_root=local_root, share_dir=share_root, sync_db=False)
    assert res2["ok"] is True
    assert res2["copied_count"] == 0
