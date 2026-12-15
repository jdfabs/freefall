import json
import eval as ev


def test_wilson_bounds():
    lo, hi = ev.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert ev.wilson(0, 0) == (0.0, 0.0)


def test_bench_summary(tmp_path):
    rows = [{"total": 1.0, "json_valid": True, "hit_norm": True, "hit_raw": False},
            {"total": 3.0, "json_valid": False}]
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"rows": rows, "vram_peak": 100}))
    s = ev.bench_summary(p)
    assert s["n"] == 2 and s["json_valid"] == 0.5 and s["hit_norm"] == 1.0 and s["total_s_median"] == 2.0


def test_api_messages(tmp_path):
    from PIL import Image
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    m = ev.to_api_messages([{"role": "user", "content": [{"type": "image", "image": "a.png"}, {"type": "text", "text": "t"}]}], tmp_path)
    assert m[0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
