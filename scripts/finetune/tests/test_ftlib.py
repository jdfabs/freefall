import json
import ftlib

SAMPLE = [
    {"messages": [
        {"role": "system", "content": "You are freefall."},
        {"role": "user", "content": [{"type": "image", "image": "images/a.png"}, {"type": "text", "text": "click ok"}]},
        {"role": "assistant", "content": '{"say":"ok","commands":[{"type":"computer.click","x":100,"y":200}],"done":false}'},
    ], "meta": {"episode": f"ep{i % 4}"}}
    for i in range(12)
]


def test_roundtrip_and_validate(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in SAMPLE) + "\n\n")
    rows = ftlib.load_jsonl(p)
    assert len(rows) == 12 and all(not ftlib.validate_row(r) for r in rows)
    assert ftlib.validate_row({"messages": [{"role": "user", "content": "x"}]})


def test_split_is_deterministic_and_grouped():
    a1, b1 = ftlib.split_rows(SAMPLE, 0.25, seed=1)
    a2, b2 = ftlib.split_rows(SAMPLE, 0.25, seed=1)
    assert (a1, b1) == (a2, b2)
    eps_a = {r["meta"]["episode"] for r in a1}
    eps_b = {r["meta"]["episode"] for r in b1}
    assert not (eps_a & eps_b) and len(a1) + len(b1) == 12


def test_split_tiny_keeps_heldout():
    tr, he = ftlib.split_rows(SAMPLE[:2], 0.0001)
    assert len(he) == 1 and len(tr) == 1


def test_images_resolved():
    prompt, ans = ftlib.split_messages(SAMPLE[0])
    assert ans.startswith("{")
    assert ftlib.collect_images(prompt, "/ds") == ["/ds/images/a.png"]
    t = ftlib.to_template_messages(prompt, "/ds")
    assert t[1]["content"][0]["image"] == "/ds/images/a.png"
    assert prompt[1]["content"][0]["image"] == "images/a.png"  # not mutated


def test_mask_labels_assistant_only():
    ids = [1, 2, 3, 4, 5, 6]
    lab = ftlib.mask_labels(ids, 4)
    assert lab == [-100] * 4 + [5, 6]


def test_pad_batch():
    b = ftlib.pad_batch([([1, 2, 3], [-100, 2, 3]), ([4], [4])], pad_id=0)
    assert b["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert b["labels"][1] == [4, -100, -100]
    assert b["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_scoring():
    gold = SAMPLE[0]["messages"][-1]["content"]
    assert ftlib.score_pair(gold, gold) == {"valid": True, "type_match": True, "click_ok": True}
    near = '```json\n{"say":"x","commands":[{"type":"computer.click","x":102,"y":201}]}\n```'
    assert ftlib.score_pair(near, gold)["click_ok"]
    far = '{"say":"x","commands":[{"type":"computer.click","x":900,"y":201}]}'
    assert not ftlib.score_pair(far, gold)["click_ok"]
    assert ftlib.score_pair("nonsense", gold)["valid"] is False
    s = ftlib.summarise([ftlib.score_pair(gold, gold), ftlib.score_pair("x", gold)])
    assert s["valid"] == 0.5 and s["n"] == 2
