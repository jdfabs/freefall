import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import build
import make_fixtures

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def eps(tmp_path_factory):
    d = tmp_path_factory.mktemp("eps")
    make_fixtures.main(d)
    return d


def run(eps, tmp_path, **kw):
    out = tmp_path / "out"
    return out, build.build(eps, out, **kw)


def rows(out, name):
    return [json.loads(l) for l in (out / f"{name}.jsonl").read_text().splitlines()]


def tree_state(p):
    return {str(f): f.stat().st_mtime_ns for f in sorted(p.rglob("*")) if f.is_file()}


def test_claude_episode_refused_and_absent(eps, tmp_path):
    out, st = run(eps, tmp_path)
    assert "sess-claude-0" in st["refused_episodes"]
    for name in ("chooser_sft", "chooser_dpo", "vlm_sft", "stt"):
        assert all(r["meta"]["session_id"] != "sess-claude-0" for r in rows(out, name))
        assert all(r["meta"]["label_source"] != "claude" for r in rows(out, name))
    assert not any("claude" in f.name for f in (out / "images").iterdir())


def test_claude_label_source_in_local_episode_refused(eps, tmp_path):
    e = tmp_path / "e"
    shutil.copytree(eps / "sess-local-0", e / "bad")
    p = e / "bad" / "steps.jsonl"
    lines = [json.loads(l) for l in p.read_text().splitlines()]
    lines[0]["label_source"] = "claude"
    p.write_text("".join(json.dumps(l) + "\n" for l in lines))
    out, st = run(e, tmp_path)
    assert "sess-local-0" in st["refused_episodes"] or "bad" in st["refused_episodes"]
    assert st["rows"]["vlm_sft"] == 0


def test_no_claude_flag():
    r = subprocess.run([sys.executable, str(ROOT / "build.py"), "--include-claude-labels", "--out", "x"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "unrecognized" in r.stderr


def test_split_by_session_disjoint_deterministic(eps, tmp_path):
    out, st = run(eps, tmp_path, val_frac=0.2, test_frac=0.2)
    seen = {}
    for name in ("chooser_sft", "chooser_dpo", "vlm_sft", "stt"):
        for r in rows(out, name):
            seen.setdefault(r["meta"]["session_id"], set()).add(r["meta"]["split"])
    assert all(len(v) == 1 for v in seen.values())
    assert set(st["sessions_per_split"]) == {"train", "val", "test"}
    out2 = tmp_path / "o2"
    build.build(eps, out2, val_frac=0.2, test_frac=0.2)
    assert (out / "splits.json").read_text() == (out2 / "splits.json").read_text()
    # per-split files contain only their split
    for sp in ("train", "val", "test"):
        for l in (out / f"vlm_sft.{sp}.jsonl").read_text().splitlines():
            assert json.loads(l)["meta"]["split"] == sp


def test_quality_filters(eps, tmp_path):
    out, st = run(eps, tmp_path, min_trust="unverified")
    c = st["counters"]
    assert c["filtered_privacy_redacted"] == 3 and c["filtered_privacy_skipped_shot"] == 3
    assert c["filtered_validation_failed"] == 3 and c["filtered_escalated_no_label"] == 3
    assert c["filtered_empty_commands"] == 3
    reqs = {r["messages"][1]["content"][1]["text"] for r in rows(out, "vlm_sft")}
    assert not any("hunter2" in t or "hard request" in t for t in reqs)


def test_outcome_labels(eps, tmp_path):
    out, st = run(eps, tmp_path)
    by = {r["meta"]["step"]: r["meta"] for r in rows(out, "vlm_sft") if r["meta"]["session_id"] == "sess-local-0"}
    assert by[0]["trust"] == 3 and by[1]["trust"] == 2
    assert set(by) == {0, 1}  # bad, reasked, cancelled, no-screen-change excluded
    out2, _ = run(eps, tmp_path / "u", min_trust="user")
    assert {r["meta"]["trust"] for r in rows(out2, "vlm_sft")} == {3}
    out3 = tmp_path / "u2"
    build.build(eps, out3, min_trust="unverified")
    assert any(r["meta"]["step"] == 5 for r in rows(out3, "vlm_sft") if r["meta"]["session_id"] == "sess-local-0")


def test_dpo_pairs(eps, tmp_path):
    out, _ = run(eps, tmp_path)
    d = rows(out, "chooser_dpo")
    assert len(d) == 3
    for r in d:
        assert r["chosen"] != r["rejected"] and r["chosen"] == "c3" and r["rejected"] == "c2"
        assert r["meta"]["outcome"] == "rated:bad"


def test_stt(eps, tmp_path):
    out, _ = run(eps, tmp_path)
    r = rows(out, "stt")
    srcs = {x["text_source"] for x in r}
    assert srcs == {"corrected", "original_flagged"}
    assert all("unreviewed" != x["text"] for x in r)
    assert all((out / x["audio"]).exists() for x in r)
    assert any(x["text"].startswith("click menu") and x["text_source"] == "corrected" for x in r)


def test_images_exist_and_source_untouched(eps, tmp_path):
    before = tree_state(eps)
    out, _ = run(eps, tmp_path)
    assert tree_state(eps) == before
    for r in rows(out, "vlm_sft"):
        assert (out / r["messages"][1]["content"][0]["image"]).exists()
    assert (out / "DATASET_CARD.md").exists() and (out / "stats.json").exists()


def test_dedup(eps, tmp_path):
    e = tmp_path / "e"
    shutil.copytree(eps / "sess-local-0", e / "a")
    shutil.copytree(eps / "sess-local-0", e / "b")
    for n in "ab":
        m = json.loads((e / n / "meta.json").read_text())
        m["session_id"] = n
        (e / n / "meta.json").write_text(json.dumps(m))
        p = e / n / "steps.jsonl"
        p.write_text(p.read_text().replace("sess-local-0", n))
    out, st = run(e, tmp_path)
    assert st["rows"]["vlm_sft"] == 2 and st["counters"]["deduped"] == 2


@pytest.mark.parametrize("w,h", [(640, 400), (1280, 720), (333, 777)])
def test_coord_round_trip_matches_rust_convention(w, h):
    cmds = [{"type": "computer.click", "x": 5, "y": h - 1},
            {"type": "computer.move", "x": w // 2, "y": h // 3},
            {"type": "computer.drag", "from": {"x": 0, "y": 0}, "to": [w - 1, h - 1]},
            {"type": "computer.drag", "from": "10,20", "to": "30,40"},
            {"type": "computer.ink", "points": [{"x": 1, "y": 2}, [3, 4]]},
            {"type": "computer.type", "text": "hi"}]
    for c in cmds:
        n = build.normalise_command(c, w, h)
        back = build.denormalise_command(n, w, h)
        flat = json.dumps(n)
        assert "1001" not in flat
        assert n["type"] == c["type"]
        if c["type"] == "computer.click":
            assert 0 <= n["x"] <= 1000 and 0 <= n["y"] <= 1000
            assert abs(back["x"] - c["x"]) <= w / 1000 + 1 and abs(back["y"] - c["y"]) <= h / 1000 + 1
            assert back["y"] <= h - 1  # Rust clamps to extent-1
    # exact values of the Rust rule: round(n*extent/1000) clamped to extent-1
    assert build.denormalise_command({"type": "computer.click", "x": 500, "y": 1000}, 640, 400) == \
        {"type": "computer.click", "x": 320.0, "y": 399.0}
    assert build.normalise_command({"type": "computer.click", "x": 320, "y": 100}, 640, 400) == \
        {"type": "computer.click", "x": 500, "y": 250}
    assert build.normalise_command({"type": "computer.type", "text": "hi"}, 640, 400) == {"type": "computer.type", "text": "hi"}


def test_vlm_row_shape(eps, tmp_path):
    out, _ = run(eps, tmp_path)
    r = rows(out, "vlm_sft")[0]
    m = r["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant"]
    assert m[1]["content"][0]["type"] == "image" and m[1]["content"][1]["type"] == "text"
    assert build.COORDS_NOTE in m[0]["content"]
    cmds = json.loads(m[2]["content"])
    assert all(0 <= c["x"] <= 1000 for c in cmds)
    assert {"session_id", "step", "label_source", "outcome"} <= set(r["meta"])
