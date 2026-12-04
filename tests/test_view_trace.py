import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import view_trace as V  # noqa: E402

from agent_tools import deliver as D  # noqa: E402
from tests.scripted import FINAL, photo, scripted_agent  # noqa: E402


def _calls(*names_args):
    return [{"step": i, "name": n, "args": a, "result": r} for i, (n, a, r) in enumerate(names_args)]


def _status(rows, rule_start):
    return [s for s, rule, _ in rows if rule.startswith(rule_start)]


def test_request_rules():
    calls = _calls(("estimate_tilt", {}, {}), ("apply_background_blur", {}, {}),
                   ("beauty_retouch", {"lip_shade": "rose"}, {}))
    rows = V.check_rules({"instruction": "写真精修，豆沙色口红"}, calls)
    assert _status(rows, "美颜") == ["ok"] and _status(rows, "口红颜色") == ["ok"]
    assert _status(rows, "背景虚化") == ["fail"]                    # blurred without being asked
    assert _status(rows, "虚化前先 analyze_depth") == ["fail"]      # and without the depth check
    rows = V.check_rules({"instruction": "背景虚化一下"}, _calls(("estimate_tilt", {}, {})))
    assert _status(rows, "背景虚化") == ["fail"]                    # asked but never blurred


def test_order_errors_and_going_back():
    calls = _calls(("apply_rotation", {"angle_deg": 1}, {}), ("propose_crops", {}, {}),
                   ("analyze_depth", {}, {}), ("apply_background_blur", {}, {}),
                   ("estimate_tilt", {"image_path": "placeholder"}, {"error": "FileNotFoundError"}))
    rows = V.check_rules({"instruction": "虚化"}, calls)
    assert _status(rows, "旋转后用 check_level") == ["warn"]
    assert _status(rows, "阶段顺序") == ["warn"] and _status(rows, "工具报错") == ["fail"]
    assert _status(rows, "虚化前先 analyze_depth") == ["ok"]
    # a revision may go back to an earlier stage
    rev = V.check_rules({"revised_from": "x", "feedback": "脸再亮一点"}, calls)
    assert not _status(rev, "阶段顺序")


def test_two_kinds_of_nudge():
    trace = [{"step": 0, "assistant": "先说说怎么修", "tool_calls": [], "nudged": True},
             {"step": 1, "tool_calls": [{"name": "estimate_tilt", "arguments": "{}"}]},
             {"step": 2, "assistant": '{"decision": "skipped", "crop": {', "tool_calls": [], "nudged": True},
             {"step": 3, "assistant": '{"decision": "skipped"}', "tool_calls": []}]
    rows = V.process_rules({"nudges": 2, "decision": "skipped"}, V.calls_of(trace), trace)
    assert ("warn", "没调用工具就回答，被提醒", "1 次") in rows
    assert ("warn", "最后的 JSON 没解析出来，被提醒重写", "1 次") in rows
    assert _status(V.process_rules({"nudges": 2}, []), "回答不合格") == ["warn"]   # no trace: counted together


def test_page_from_a_scripted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "INDEX", tmp_path / "index.jsonl")
    a = scripted_agent(monkeypatch, [[("estimate_tilt", {})],
                                     [("apply_rotation", {"angle_deg": 1.0, "image_path": "any.png"})],
                                     [("check_level", {})], FINAL], export=())
    a.run(str(photo(tmp_path)), instruction="拉平", run_dir=tmp_path / "run")
    page = V.render(tmp_path / "run")
    text = page.read_text(encoding="utf-8")
    assert page.name == "trace.html" and "apply_rotation" in text and "data:image/jpeg;base64," in text
    assert "工具选择检查" in text and "代码会改写" in text
    json.loads((tmp_path / "run" / "trace.json").read_text(encoding="utf-8"))   # trace untouched
