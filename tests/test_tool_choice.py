import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import view_trace as V  # noqa: E402

from agent_tools import deliver as D  # noqa: E402
from evals import tool_choice as T  # noqa: E402
from tests.scripted import FINAL, photo, scripted_agent  # noqa: E402


def _calls(*items):
    """(name, args) or (name, args, result) -> the call list view_trace.calls_of makes."""
    out = []
    for i, it in enumerate(items):
        name, args, res = (*it, {}) if len(it) == 2 else it
        out.append({"step": i, "name": name, "args": args, "result": res})
    return out


def test_call_no_call_and_args():
    calls = _calls(("estimate_tilt", {}),
                   ("beauty_retouch", {"level": "natural"}),
                   ("beauty_retouch", {"level": "xiezhen", "avoid": ["shape"], "lip_shade": "rose"}),
                   ("apply_crop", {"rect": {}}, {"error": "bad rect"}))
    ev = T.evaluate
    assert ev({"call": "beauty_retouch"}, calls)[0] == "pass"
    assert ev({"call": "apply_crop"}, calls) == ("fail", "第 3 步 apply_crop 报错")     # tried, but it failed
    assert ev({"call": ["apply_style", "apply_color"]}, calls) == ("fail", "没有调用")
    assert ev({"no_call": ["analyze_depth", "apply_background_blur"]}, calls)[0] == "pass"
    assert ev({"no_call": "estimate_tilt"}, calls)[0] == "fail"
    # arguments are read from the last successful call: the one that is applied
    assert ev({"arg": "beauty_retouch.level", "eq": "xiezhen"}, calls)[0] == "pass"
    assert ev({"arg": "beauty_retouch.avoid", "has": "shape"}, calls)[0] == "pass"
    assert ev({"arg": "beauty_retouch.avoid", "has": "eyes"}, calls)[0] == "fail"
    assert ev({"arg": "beauty_retouch.params", "absent": True}, calls)[0] == "pass"
    # a rule about how a tool is used does not apply when it was never called (not a free pass)
    assert ev({"arg": "apply_retouch.params.clothes_smooth", "absent": True, "if_called": True}, calls)[0] == "na"
    assert ev({"arg": "apply_retouch.params.clothes_smooth", "gt": 0}, calls)[0] == "fail"   # never called
    assert ev({"any": [{"arg": "apply_style.style", "eq": "film"},
                       {"arg": "beauty_retouch.lip_shade", "eq": "rose"}]}, calls)[0] == "pass"


def test_order_depth_and_numbers():
    ev = T.evaluate
    blur = _calls(("analyze_depth", {}, {"verdict": "mixed_depth", "suggested_strength": [45, 75]}),
                  ("apply_background_blur", {"strength": 80}), ("apply_background_blur", {"strength": 60}))
    assert ev({"before": ["analyze_depth", "apply_background_blur"]}, blur)[0] == "pass"
    assert ev({"before": ["suggest_styles", "apply_style"]}, blur)[0] == "na"
    assert ev({"blur_follows_depth": True}, blur)[0] == "pass"            # the last blur (60) counts
    assert ev({"blur_follows_depth": True}, blur[:2])[0] == "fail"        # 80 is over the range
    assert ev({"blur_follows_depth": True}, blur[1:])[0] == "fail"        # no depth check first
    shallow = _calls(("analyze_depth", {}, {"verdict": "already_shallow", "suggested_strength": [0, 35]}))
    assert ev({"blur_follows_depth": True}, shallow)[0] == "pass"         # skipping is right here
    wall = _calls(("analyze_depth", {}, {"verdict": "sharp_background", "suggested_strength": [35, 60]}),
                  ("apply_background_blur", {"strength": 20}))
    assert ev({"blur_follows_depth": True}, wall)[0] == "pass"            # <= 30 for a wall behind is right
    rot = _calls(("apply_rotation", {"angle_deg": -3.2}))
    assert ev({"arg": "apply_rotation.angle_deg", "between": [-4, -2]}, rot)[0] == "pass"
    ref = _calls(("match_reference", {"reference_path": "C:\\x\\samples\\film.jpg"}))
    assert ev({"arg": "match_reference.reference_path", "endswith": "film.jpg"}, ref)[0] == "pass"


def test_retouch_caps_count_the_preset():
    ev = T.evaluate
    caps = {"retouch_max": {"skin_smoothing": 0, "face_slim": 0, "body_slim": 0}}
    preset = _calls(("apply_retouch", {"preset": "pixcake_natural", "params": {"face_slim": 0, "body_slim": 0}}))
    st, detail = ev(caps, preset)
    assert st == "fail" and "skin_smoothing = 35" in detail          # the preset smooths the skin
    assert ev({"retouch_max": {"face_slim": 0, "body_slim": 0}}, preset)[0] == "pass"   # slimming zeroed
    assert ev(caps, _calls(("apply_retouch", {"params": {"clothes_smooth": 60}})))[0] == "pass"
    assert ev(caps, _calls(("estimate_tilt", {})))[0] == "na"
    assert T.effective_retouch({"preset": "pixcake_natural"})["face_slim"] == 15


def test_compare_with_the_revised_run():
    ev = T.evaluate
    base = {"blur": {"strength": 60}, "color_params": {"params": {"tint": 12}},
            "crop_rect": {"x": 0, "y": 0, "w": 100, "h": 100}}
    assert ev({"arg": "apply_background_blur.strength", "lt_base": "blur.strength"},
              _calls(("apply_background_blur", {"strength": 40})), base)[0] == "pass"
    # temperature was not set last time, so it was 0
    assert ev({"arg": "apply_color.params.temperature", "gt_base": "color_params.params.temperature"},
              _calls(("apply_color", {"params": {"temperature": 8}})), base)[0] == "pass"
    assert ev({"arg": "apply_crop.rect", "area_gt_base": "crop_rect"},
              _calls(("apply_crop", {"rect": {"x": 0, "y": 0, "w": 90, "h": 100}})), base)[0] == "fail"
    assert ev({"arg": "apply_background_blur.strength", "lt_base": "blur.strength"},
              _calls(("apply_background_blur", {"strength": 40})), {})[0] == "na"


def test_negations_in_the_keyword_heuristic():
    beauty = V.REQUESTS[0][1]
    assert V.mention("调一下颜色就好，不要美颜，背景也不要虚化", ("虚化",)) == "refused"
    assert V.mention("调一下颜色就好，不要美颜，背景也不要虚化", beauty) == "refused"
    assert V.mention("写真精修，但不要瘦脸", beauty) == "asked"
    assert V.mention("不要太强的美颜", ("美颜",)) == "asked"
    assert V.mention("只做背景虚化，别的都别动", ("虚化",)) == "asked"
    assert V.mention("Light natural beauty retouch, please don't slim the face.", beauty) == "asked"
    assert V.mention("调色", ("虚化",)) is None
    rows = V.request_rules({"instruction": "人像精修，背景保持清晰，不要虚化"},
                           _calls(("beauty_retouch", {}), ("apply_background_blur", {})))
    assert ("fail", "背景虚化 apply_background_blur", "说了不要，却做了") in rows


def test_real_case_file():
    if not T.CASES.exists():
        pytest.skip("no case file")
    photos, cases = T.load_cases()
    # the photos are not published (FiveK is for research use only), so only check them where they are
    have_photos = all((T.ROOT / p).is_file() for p in photos.values())
    assert T.check_cases(photos, cases, check_files=have_photos) == []
    for c in cases:                                          # every rule can be put in words
        assert all(T.describe(k) for k in c["checks"])
    assert len({c["id"] for c in cases}) == len(cases) >= 30


def test_scripted_run_score_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "INDEX", tmp_path / "index.jsonl")
    cases_file = tmp_path / "cases.json"
    cases_file.write_text(json.dumps({"photos": {"p": str(photo(tmp_path))}, "cases": [
        {"id": "lvl", "photo": "p", "tags": ["scope"], "instruction": "只拉平", "checks": [
            {"call": "apply_rotation", "src": "prompt"},
            {"arg": "apply_rotation.angle_deg", "between": [0.5, 1.5], "src": "prompt"},
            {"no_call": ["apply_crop", "apply_color"], "src": "intent"}]},
        {"id": "rev", "revise_of": "lvl", "tags": ["revise"], "instruction": "再多转一点", "checks": [
            {"arg": "apply_rotation.angle_deg", "gt_base": "angle_deg", "src": "intent"},
            {"no_call": "apply_crop", "src": "prompt"}]}]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "eval"
    first = scripted_agent(monkeypatch, [[("estimate_tilt", {})], [("apply_rotation", {"angle_deg": 1.0})],
                                         [("check_level", {})], FINAL], export=())
    assert T.run_one("lvl", out, cases_file, agent=first)["ok"]
    second = scripted_agent(monkeypatch, [[("apply_rotation", {"angle_deg": 1.5})], [("check_level", {})], FINAL],
                            export=())
    assert T.run_one("rev", out, cases_file, agent=second)["ok"]
    assert (out / "index.jsonl").exists()                    # test runs stay out of runs/index.jsonl

    rows, s = T.score_dir(out, cases_file)
    assert [r["status"] for r in rows] == ["pass", "pass"]
    assert s["passed"] == 2 and s["by_src"]["intent"]["rate"] == 1.0
    assert rows[0]["path"][1][0] == "apply_rotation"
    report = (out / "report.html").read_text(encoding="utf-8")
    assert "工具选择测评" in report and 'href="lvl/trace.html"' in report
    page = (out / "lvl" / "trace.html").read_text(encoding="utf-8")
    assert "测评用例的标注检查" in page and "[用户意图] 不调用 apply_crop、apply_color" in page
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert saved["summary"]["scored"] == 2
