"""Tool-choice test set: does the agent call the tools an instruction asks for, and only those?

Each case in evals/tool_choice_cases.json (private, like its photos) is one instruction on one photo,
or one piece of feedback on an earlier case (a revision). Its checks are labelled by hand, and each
says where its rule comes from:
  prompt  the system prompt or a tool description states it: a failure means the model broke a rule
          it was given
  intent  only the user's words imply it: a failure means the prompt has no such rule yet
Every case also gets the process checks of scripts/view_trace.py (order, call limits, tool errors,
final answer).

    python evals/tool_choice.py check                         # validate the case file (free)
    python evals/tool_choice.py run                           # every case -> runs/eval_tool_choice_<time>/
    python evals/tool_choice.py run --only full_hz,vague_hz   # some cases (a revision brings its base)
    python evals/tool_choice.py run --resume runs/eval_tool_choice_<time>   # finish the missing cases
    python evals/tool_choice.py score runs/eval_tool_choice_<time>          # re-score, rewrite the report
    python evals/tool_choice.py export runs/eval_tool_choice_<time> evals/results/tool_choice_<date>
                                         # results + traces to publish: no pictures, no local paths

Every case is one real agent run, so it costs model calls. Cases run in separate processes, --workers
at a time. Output: <out>/<case>/ (the run folder with trace.json and trace.html), results.json and
report.html.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evals" / "tool_choice_cases.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import view_trace as V  # noqa: E402

KINDS = ("any", "call", "no_call", "arg", "before", "blur_follows_depth", "retouch_max")
# apply_retouch settings a check may cap (preset values count: params override the preset)
RETOUCH_KEYS = ("skin_smoothing", "skin_even_tone", "skin_brighten", "eye_brighten", "face_slim", "body_slim",
                "clothes_smooth")
SRC_LABEL = {"prompt": "提示词规定", "intent": "用户意图"}
OPS = ("eq", "in", "has", "absent", "present", "gt", "lt", "between", "endswith", "gt_base", "lt_base",
       "area_gt_base")
MISSING = object()


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #
def load_cases(path: str | Path = CASES) -> tuple[dict, list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["photos"], data["cases"]


def photo_path(photos: dict, key: str) -> Path:
    return (ROOT / photos[key]).resolve()


def kind_of(chk: dict) -> str:
    return next(k for k in KINDS if k in chk)


def _names(x) -> list[str]:
    return list(x) if isinstance(x, list) else [x]


def _tools_in(chk: dict) -> list[str]:
    k = kind_of(chk)
    if k == "any":
        return [t for c in chk["any"] for t in _tools_in(c)]
    if k in ("call", "no_call"):
        return _names(chk[k])
    if k == "before":
        return list(chk["before"])
    if k == "arg":
        return [chk["arg"].split(".")[0]]
    if k == "retouch_max":
        return ["apply_retouch"]
    return ["analyze_depth", "apply_background_blur"]


def check_cases(photos: dict, cases: list[dict], check_files: bool = True) -> list[str]:
    """Problems in the case file: unknown photos, tools, arguments or enum values, duplicate ids.
    check_files=False skips looking for the photos (they are not in the public repository)."""
    from agent_tools import TOOLS
    schema = {t["name"]: t["input_schema"]["properties"] for t in TOOLS}
    problems, ids = [], Counter(c.get("id") for c in cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    for k, p in photos.items():
        if check_files and not (ROOT / p).is_file():
            problems.append(f"photo {k}: {p} not found (see evals/tool_choice_photos/SOURCES.md)")
    first_runs = {c["id"] for c in cases if not c.get("revise_of")}

    def arg_problems(cid, chk):
        out = []
        tool, _, key = chk["arg"].partition(".")
        top = key.split(".")[0]
        if tool in schema and top not in schema[tool]:
            out.append(f"{cid}: {tool} has no argument {top}")
        prop = schema.get(tool, {}).get(top, {})
        if "." not in key and "eq" in chk and "enum" in prop and chk["eq"] not in prop["enum"]:
            out.append(f"{cid}: {chk['eq']!r} is not a {tool}.{top} value")
        if "has" in chk and "enum" in prop.get("items", {}) and chk["has"] not in prop["items"]["enum"]:
            out.append(f"{cid}: {chk['has']!r} is not a {tool}.{top} item")
        if not any(op in chk for op in OPS):
            out.append(f"{cid}: arg check without an operator: {chk}")
        return out

    for c in cases:
        cid = c.get("id")
        if c.get("revise_of"):
            if c["revise_of"] not in first_runs:
                problems.append(f"{cid}: revise_of {c['revise_of']} is not a first-run case")
        elif c.get("photo") not in photos:
            problems.append(f"{cid}: unknown photo {c.get('photo')}")
        if c.get("reference") and c["reference"] not in photos:
            problems.append(f"{cid}: unknown reference {c['reference']}")
        for chk in c.get("checks", []):
            if sum(k in chk for k in KINDS) != 1:
                problems.append(f"{cid}: a check needs exactly one of {KINDS}: {chk}")
                continue
            if chk.get("src") not in SRC_LABEL:
                problems.append(f"{cid}: src must be prompt or intent: {chk}")
            problems += [f"{cid}: unknown tool {t}" for t in _tools_in(chk) if t not in schema]
            if "retouch_max" in chk:
                problems += [f"{cid}: retouch_max knows no {key}" for key in chk["retouch_max"]
                             if key not in RETOUCH_KEYS]
            subs = chk["any"] if "any" in chk else [chk]
            for s in subs:
                if "arg" in s:
                    problems += arg_problems(cid, s)
    return problems


def describe(chk: dict) -> str:
    """The rule of a check in words."""
    k = kind_of(chk)
    if k == "any":
        return " 或 ".join(describe(c) for c in chk["any"])
    if k == "call":
        return "调用 " + " 或 ".join(_names(chk["call"]))
    if k == "no_call":
        return "不调用 " + "、".join(_names(chk["no_call"]))
    if k == "before":
        return f"{chk['before'][0]} 在 {chk['before'][1]} 之前"
    if k == "blur_follows_depth":
        return "虚化强度在 analyze_depth 的建议范围内"
    if k == "retouch_max":
        return "apply_retouch 实际生效的 " + "、".join(f"{key} ≤ {v}" for key, v in chk["retouch_max"].items()) \
            + "（含预设）"
    op = next(o for o in OPS if o in chk)
    words = {"eq": "=", "in": "属于", "has": "包含", "absent": "不设", "present": "设了", "gt": ">", "lt": "<",
             "between": "在", "endswith": "以…结尾", "gt_base": "> 上一版的", "lt_base": "< 上一版的",
             "area_gt_base": "面积 > 上一版的"}
    val = "" if op in ("absent", "present") else " " + json.dumps(chk[op], ensure_ascii=False)
    return f"{chk['arg']} {words[op]}{val}" + ("（调用了才算）" if chk.get("if_called") else "")


# --------------------------------------------------------------------------- #
# Checking one run
# --------------------------------------------------------------------------- #
def _ok_calls(calls: list[dict], tool: str) -> list[dict]:
    return [c for c in calls if c["name"] == tool and not c["result"].get("error")]


def _get(d, dotted: str):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return MISSING
        cur = cur[k]
    return cur


def _empty(v) -> bool:
    return v is MISSING or v is None or v is False or v in ("", 0, [], {})


def _fmt(v) -> str:
    return "（没设）" if v is MISSING else json.dumps(v, ensure_ascii=False)


def _area(r) -> float:
    return float(r.get("w", 0)) * float(r.get("h", 0)) if isinstance(r, dict) else 0.0


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _compare(chk: dict, key: str, v, base: dict | None) -> tuple[str, str]:
    shown = f"{key} = {_fmt(v)}"
    if "eq" in chk:
        return ("pass" if v == chk["eq"] else "fail"), shown
    if "in" in chk:
        return ("pass" if v in chk["in"] else "fail"), shown
    if "has" in chk:
        return ("pass" if isinstance(v, list) and chk["has"] in v else "fail"), shown
    if "absent" in chk:
        return ("pass" if _empty(v) else "fail"), shown
    if "present" in chk:
        return ("pass" if not _empty(v) else "fail"), shown
    if "endswith" in chk:
        ok = isinstance(v, str) and v.replace("\\", "/").lower().endswith(chk["endswith"].lower())
        return ("pass" if ok else "fail"), shown
    if "between" in chk:
        lo, hi = chk["between"]
        return ("pass" if _num(v) and lo <= v <= hi else "fail"), shown
    if "gt" in chk or "lt" in chk:
        if not _num(v):
            return "fail", shown
        ok = v > chk["gt"] if "gt" in chk else v < chk["lt"]
        return ("pass" if ok else "fail"), shown
    if base is None:
        return "na", shown + "；没有上一版可比"
    if "area_gt_base" in chk:
        b = _get(base, chk["area_gt_base"])
        if not isinstance(b, dict):
            return "na", "上一版没有裁切"
        ok = _area(v) > _area(b)
        return ("pass" if ok else "fail"), f"面积 {_area(v):,.0f} vs 上一版 {_area(b):,.0f}"
    op = "gt_base" if "gt_base" in chk else "lt_base"
    b = _get(base, chk[op])
    if b is MISSING or b is None:
        if op == "lt_base":
            return "na", f"上一版没有 {chk[op]}"
        b = 0                                      # a slider the last version did not set is 0
    if not _num(v):
        return "fail", shown + f"；上一版 {b}"
    ok = v > b if op == "gt_base" else v < b
    return ("pass" if ok else "fail"), shown + f"；上一版 {b}"


def _blur_vs_depth(calls: list[dict]) -> tuple[str, str]:
    depth, blur = _ok_calls(calls, "analyze_depth"), _ok_calls(calls, "apply_background_blur")
    if not depth:
        return ("fail", "虚化前没有 analyze_depth") if blur else ("na", "没判断景深，也没虚化")
    res = depth[-1]["result"]
    verdict = res.get("verdict")
    lo, hi = (res.get("suggested_strength") or [0, 100])[:2]
    if verdict in ("already_shallow", "sharp_background"):
        lo = 0                    # "add little or skip" / "a wall right behind: <= 30 or skip" are right too
    if not blur:
        st = "pass" if verdict in ("already_shallow", "sharp_background", "no_subject") else "na"
        return st, f"{verdict}（可用 {lo}-{hi}）：没有虚化"
    s = blur[-1]["args"].get("strength")
    ok = _num(s) and lo <= s <= hi
    return ("pass" if ok else "fail"), f"{verdict}（可用 {lo}-{hi}）：强度 {s}"


def evaluate(chk: dict, calls: list[dict], base: dict | None = None) -> tuple[str, str]:
    """(pass / fail / na, detail) of one labelled check on a run's tool calls."""
    k = kind_of(chk)
    if k == "any":
        subs = [evaluate(c, calls, base) for c in chk["any"]]
        st = ("pass" if any(s == "pass" for s, _ in subs) else
              "na" if all(s == "na" for s, _ in subs) else "fail")
        return st, "；".join(d for _, d in subs)
    if k == "call":
        names = _names(chk["call"])
        done = [n for n in names if _ok_calls(calls, n)]
        if done:
            return "pass", "调用了 " + "、".join(done)
        tried = [f"第 {c['step']} 步 {c['name']} 报错" for c in calls if c["name"] in names]
        return "fail", "；".join(tried) if tried else "没有调用"
    if k == "no_call":
        bad = [f"第 {c['step']} 步 {c['name']}" for c in calls if c["name"] in _names(chk["no_call"])]
        return ("fail", "调用了：" + "、".join(bad)) if bad else ("pass", "没有调用")
    if k == "before":
        a, b = chk["before"]
        names = [c["name"] for c in calls]
        if b not in names:
            return "na", f"没有调用 {b}"
        ok = a in names and names.index(a) < names.index(b)
        return ("pass" if ok else "fail"), (f"{a} 在前" if ok else f"{b} 之前没有 {a}")
    if k == "blur_follows_depth":
        return _blur_vs_depth(calls)
    if k == "retouch_max":
        return _retouch_max(chk["retouch_max"], calls)
    tool, _, key = chk["arg"].partition(".")
    done = _ok_calls(calls, tool)
    if not done:          # "if_called": the rule is about how the tool is used, so it does not apply
        return ("na" if chk.get("if_called") else "fail"), f"没有成功调用 {tool}"
    return _compare(chk, key, _get(done[-1]["args"], key), base)


def effective_retouch(args: dict) -> dict:
    """The settings apply_retouch really used: the preset's values, overridden by params."""
    from agent_tools.people import PRESETS
    eff = dict(PRESETS.get(args.get("preset"), {}))
    eff.update({k: v for k, v in (args.get("params") or {}).items() if k != "local"})
    return eff


def _retouch_max(limits: dict, calls: list[dict]) -> tuple[str, str]:
    done = _ok_calls(calls, "apply_retouch")
    if not done:
        return "na", "没有调用 apply_retouch"
    args = done[-1]["args"]
    eff = effective_retouch(args)
    over = [k for k, lim in limits.items() if _num(eff.get(k)) and eff[k] > lim]
    shown = f"preset {args.get('preset') or '无'}：" + "、".join(f"{k} = {eff.get(k, 0)}" for k in limits)
    return ("fail" if over else "pass"), shown


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def score_case(case: dict, run_dir: Path, base_dir: Path | None = None) -> dict:
    """Labelled checks + process checks of one case's run folder."""
    row = {"id": case["id"], "instruction": case["instruction"], "photo": case.get("photo"),
           "reference": case.get("reference"), "revise_of": case.get("revise_of"), "tags": case.get("tags", []),
           "run_dir": str(run_dir)}
    meta = _read_json(run_dir / "case_meta.json") or {}
    data = _read_json(run_dir / "trace.json")
    row["seconds"] = meta.get("seconds")
    if meta.get("skipped"):
        return {**row, "status": "skipped", "error": meta["skipped"]}
    if data is None:
        return {**row, "status": "error" if meta else "missing", "error": meta.get("error") or "no trace.json"}
    result, trace = data.get("result") or {}, data.get("trace") or []
    calls = V.calls_of(trace)
    base = None
    if base_dir is not None:
        base = (_read_json(base_dir / "trace.json") or {}).get("result")
    checks = []
    for chk in case["checks"]:
        st, detail = evaluate(chk, calls, base)
        kind = kind_of(chk)
        if kind == "any":                       # counted as the kind of its alternatives (all arg checks here)
            kind = kind_of(chk["any"][0])
        if kind == "retouch_max":               # an edit nobody asked for: overreach, like a forbidden call
            kind = "no_call"
        checks.append({"kind": kind, "src": chk["src"], "rule": describe(chk), "note": chk.get("desc", ""),
                       "added": chk.get("added", ""), "status": st, "detail": detail})
    process = [{"status": s, "rule": r, "detail": d} for s, r, d in V.process_rules(result, calls, trace)]
    usage = result.get("usage") or {}
    return {**row,
            "status": "fail" if any(c["status"] == "fail" for c in checks) else "pass",
            "checks": checks, "process": process,
            "path": [[c["name"], V._flag(c["result"])] for c in calls],
            "tool_errors": sum(1 for c in calls if c["result"].get("error")),
            "steps": result.get("steps"), "calls": len(calls), "nudges": result.get("nudges") or 0,
            "decision": result.get("decision"), "model": result.get("model"),
            "prompt_tokens": usage.get("prompt_tokens") or 0, "completion_tokens": usage.get("completion_tokens") or 0,
            "image": result.get("image"),
            "final": (data.get("state") or {}).get("preview_path") or result.get("preview_path")}


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _rate(c: Counter) -> dict:
    n = c["pass"] + c["fail"]
    return {"pass": c["pass"], "fail": c["fail"], "na": c["na"], "rate": round(c["pass"] / n, 3) if n else None}


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if "checks" in r]
    by_src, by_kind, by_src_kind = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    by_tag = defaultdict(Counter)
    process = defaultdict(Counter)
    for r in scored:
        for c in r["checks"]:
            by_src[c["src"]][c["status"]] += 1
            kind = "order" if c["kind"] in ("before", "blur_follows_depth") else c["kind"]
            by_kind[kind][c["status"]] += 1
            by_src_kind[f"{c['src']}:{kind}"][c["status"]] += 1
        for t in r["tags"]:
            by_tag[t]["cases"] += 1
            by_tag[t]["passed"] += r["status"] == "pass"
        for p in r["process"]:
            if p["status"] in ("warn", "fail"):
                process[p["rule"]][p["status"]] += 1
    tokens_in = sum(r.get("prompt_tokens", 0) for r in scored)
    return {
        "cases": len(rows), "scored": len(scored),
        "passed": sum(r["status"] == "pass" for r in rows), "failed": sum(r["status"] == "fail" for r in rows),
        "errors": sum(r["status"] in ("error", "missing") for r in rows),
        "skipped": sum(r["status"] == "skipped" for r in rows),
        "by_src": {k: _rate(v) for k, v in by_src.items()},
        "by_kind": {k: _rate(v) for k, v in by_kind.items()},
        "by_src_kind": {k: _rate(v) for k, v in sorted(by_src_kind.items())},
        "by_tag": {k: dict(v) for k, v in sorted(by_tag.items())},
        "process": {k: dict(v) for k, v in sorted(process.items(), key=lambda kv: -sum(kv[1].values()))},
        "runs_with_tool_errors": sum(r["tool_errors"] > 0 for r in scored),
        "runs_nudged": sum(r["nudges"] > 0 for r in scored),
        "runs_without_final_json": sum(r["decision"] in (None, "unknown") for r in scored),
        "prompt_tokens": tokens_in, "completion_tokens": sum(r.get("completion_tokens", 0) for r in scored),
        "avg_steps": round(sum(r["steps"] or 0 for r in scored) / len(scored), 1) if scored else None,
        "seconds": round(sum(r.get("seconds") or 0 for r in rows)),
        "models": sorted({r["model"] for r in scored if r.get("model")}),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
_e = V._e


def _pct(d: dict | None) -> str:
    if not d or d.get("rate") is None:
        return "–"
    return f"{d['rate'] * 100:.0f}%"


def _tile(label: str, big: str, small: str) -> str:
    return f'<div class="tile"><div class="big">{_e(big)}</div><div class="lbl2">{_e(label)}</div><div class="muted sm">{_e(small)}</div></div>'


def _link(r: dict, out: Path) -> str:
    page = Path(r["run_dir"]) / "trace.html"
    if not page.exists():
        return _e(r["id"])
    return f'<a href="{_e(page.relative_to(out).as_posix())}">{_e(r["id"])}</a>'


def write_report(out: Path, rows: list[dict], s: dict) -> Path:
    sym = {"pass": "✓", "fail": "✗", "na": "–"}
    kinds = [("call", "要求的工具调用了", "该调用的工具都调用了，没有报错"),
             ("no_call", "没越权", "用户没要或说了不要的工具、磨皮瘦脸都没出现"),
             ("arg", "参数对了", "档位、口红色号、avoid、强度、风格名等"),
             ("order", "顺序和景深", "先判断景深再虚化、强度在建议范围内等")]
    tiles = [_tile("用例全对", f"{s['passed']}/{s['scored']}",
                   f"另有 {s['errors']} 条没跑完、{s['skipped']} 条不适用" if s["errors"] or s["skipped"] else "每条用例的标注检查全部通过")]
    tiles += [_tile(lbl, _pct(s["by_kind"].get(k)),
                    f"{(s['by_kind'].get(k) or {}).get('pass', 0)}/{(s['by_kind'].get(k) or {}).get('pass', 0) + (s['by_kind'].get(k) or {}).get('fail', 0)} · {hint}")
              for k, lbl, hint in kinds]
    tiles.append(_tile("有工具报错的运行", f"{s['runs_with_tool_errors']}/{s['scored']}",
                       f"被提醒 {s['runs_nudged']} 次运行；没有最后 JSON {s['runs_without_final_json']} 次"))

    src_rows = []
    for src, how in (("prompt", "提示词里写明了，模型没照做：改写法、加例子，或在代码里强制"),
                     ("intent", "提示词里没有这条规则：需要新增规则（比如“只做某一项”时跳过其他阶段）")):
        d = s["by_src"].get(src)
        if d:
            kinds_txt = "；".join(f"{k} {_pct(s['by_src_kind'].get(f'{src}:{k}'))}" for k, *_ in kinds
                                 if s["by_src_kind"].get(f"{src}:{k}"))
            src_rows.append(f"<tr><th>{SRC_LABEL[src]}</th><td>{d['pass']}/{d['pass'] + d['fail']}</td>"
                            f"<td><b>{_pct(d)}</b></td><td>{_e(kinds_txt)}</td><td class='muted'>{_e(how)}</td></tr>")

    tag_rows = "".join(f"<tr><th>{_e(t)}</th><td>{v.get('passed', 0)}/{v.get('cases', 0)}</td></tr>"
                       for t, v in s["by_tag"].items())

    fails = []
    for r in rows:
        bad = [c for c in r.get("checks", []) if c["status"] == "fail"]
        if r["status"] in ("error", "missing"):
            fails.append(f'<div class="case"><h3>{_link(r, out)}</h3> <span class="muted">{_e(r["instruction"])}</span>'
                         f'<div class="bad">没跑完：{_e(r.get("error"))}</div></div>')
        elif bad:
            items = "".join(f'<tr class="r-fail"><td class="st">✗</td><td><span class="src src-{c["src"]}">{SRC_LABEL[c["src"]]}</span> '
                            f'{_e(c["rule"])}' + ('<span class="tag">第一轮后补充</span>' if c.get("added") else "")
                            + f'<div class="muted sm">{_e(c["note"])}</div></td><td>{_e(c["detail"])}</td></tr>'
                            for c in bad)
            fails.append(f'<div class="case"><h3>{_link(r, out)}</h3> <span class="muted">{_e(r["instruction"])}</span>'
                         f'<table class="rules">{items}</table></div>')

    case_rows = []
    for r in rows:
        thumbs = "".join(f'<img src="{t}" alt="">' for t in (V.thumb(r.get("image"), 150), V.thumb(r.get("final"), 150)) if t)
        path = "".join(V._chip(n, None, f) for n, f in r.get("path", []))
        ck = r.get("checks", [])
        n_ok, n_bad = sum(c["status"] == "pass" for c in ck), sum(c["status"] == "fail" for c in ck)
        pr = r.get("process", [])
        p_warn, p_fail = sum(p["status"] == "warn" for p in pr), sum(p["status"] == "fail" for p in pr)
        status = {"pass": "✓ 全对", "fail": "✗ 有错", "error": "没跑完", "missing": "没跑", "skipped": "不适用"}[r["status"]]
        instr = r["instruction"] + (f"（修改 {r['revise_of']}）" if r.get("revise_of") else "") + \
            (f"（样片 {r['reference']}）" if r.get("reference") else "")
        case_rows.append(
            f'<tr class="c-{r["status"]}"><td>{_link(r, out)}<div class="muted sm">{_e(" ".join(r["tags"]))}</div></td>'
            f'<td class="th2">{thumbs}</td><td>{_e(instr)}<div class="path">{path}</div></td>'
            f'<td class="nowrap">{status}<div class="sm">标注 ✓{n_ok} ✗{n_bad}</div><div class="sm muted">流程 !{p_warn} ✗{p_fail}</div></td>'
            f'<td class="num">{_e(r.get("steps") or "")}</td><td class="num">{V._n(r.get("prompt_tokens")) if r.get("prompt_tokens") else ""}</td>'
            f'<td class="num">{_e(r.get("seconds") or "")}</td></tr>')

    proc_rows = "".join(f"<tr><th>{_e(rule)}</th><td>{v.get('fail', 0)}</td><td>{v.get('warn', 0)}</td></tr>"
                        for rule, v in s["process"].items())
    models = "、".join(s["models"]) or "?"
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>工具选择测评 · {_e(out.name)}</title>
<style>{V.CSS}{CSS}</style></head><body><main>
<h1>工具选择测评</h1>
<p class="muted">{_e(out.name)} · 模型 {_e(models)} · {s['cases']} 条用例 · 输入 {V._n(s['prompt_tokens'])} token、输出
{V._n(s['completion_tokens'])} token · 平均 {s['avg_steps']} 步 · 合计运行 {round((s['seconds'] or 0) / 60)} 分钟（并行前的总和）</p>
<p>每条用例是一句指令加一张照片（或者对前一条结果的修改意见），并标注了应该调用和不该调用的工具、关键参数和顺序。
每条检查都注明来源：<span class="src src-prompt">提示词规定</span> 表示系统提示词或工具说明里写明了，
<span class="src src-intent">用户意图</span> 表示只有用户的话这么要求，提示词里没有对应规则。</p>
<div class="tiles">{"".join(tiles)}</div>
<h2>按规则来源</h2>
<table class="meta"><tr><th>来源</th><th>通过</th><th>通过率</th><th>分项</th><th>没通过说明什么</th></tr>{"".join(src_rows)}</table>
<h2>没通过的检查</h2>{"".join(fails) or '<p class="muted">没有。</p>'}
<h2>全部用例</h2>
<table class="cases"><tr><th>用例</th><th>原图 → 成片</th><th>指令 / 工具路径</th><th>结果</th><th>步数</th><th>输入 token</th><th>秒</th></tr>
{"".join(case_rows)}</table>
<div class="legend">{"".join(f'<span class="chip s-{x}">{V.LABEL[x]}</span>' for x in V.ORDER)}
<span class="chip err">报错</span><span class="chip warnc">检查没过</span></div>
<h2>按类别</h2><table class="meta"><tr><th>类别</th><th>全对 / 用例</th></tr>{tag_rows}</table>
<h2>流程检查（每条运行都查）</h2>
<p class="muted">和单条轨迹页的规则一样：工作流顺序、调用次数上限、工具报错、最后的 JSON。下面是没通过或有警告的规则和次数。</p>
<table class="meta"><tr><th>规则</th><th>✗ 次数</th><th>! 次数</th></tr>{proc_rows or '<tr><td colspan="3" class="muted">都通过了</td></tr>'}</table>
<h2>怎么读、有哪些限制</h2>
<ul>
<li>点用例名打开那次运行的完整轨迹页：每一步模型说了什么、选了什么参数、工具返回了什么，最上面是这条用例的标注检查。</li>
<li>每条用例只跑了一次。模型有随机性，同一条指令再跑一次可能走不同的路，结论要看整体比例，单条不稳。</li>
<li>标注是人定的：<span class="src src-intent">用户意图</span> 的检查代表“用户这么说，合理的修图师会这么做”，不一定是提示词的错，但都是提示词没覆盖的地方。</li>
<li>检查的是模型给的参数（代码改写路径之前）；参数检查看的是这个工具最后一次成功调用，也就是真正生效的那次。</li>
</ul>
</main></body></html>"""
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


CSS = """
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin:14px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.tile .big{font-size:26px;font-weight:700}.lbl2{font-weight:600}.sm{font-size:12.5px}
.src{display:inline-block;font-size:11.5px;border-radius:6px;padding:0 6px;color:#fff;white-space:nowrap}
.src-prompt{background:#2563eb}.src-intent{background:#d97706}
.case{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:10px 0}
.cases td{vertical-align:top}.cases .th2 img{height:64px;width:auto;margin:0 4px 0 0;border-radius:4px;border:1px solid var(--line)}
.cases .th2{white-space:nowrap}.num{text-align:right;white-space:nowrap}.nowrap{white-space:nowrap}
.c-fail td:first-child{border-left:3px solid var(--fail)}.c-pass td:first-child{border-left:3px solid var(--ok)}
.c-error td:first-child,.c-missing td:first-child{border-left:3px solid var(--warn)}
.meta td,.meta th{vertical-align:top}
"""


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def run_one(case_id: str, out: Path, cases_path: str | Path = CASES, agent=None) -> dict:
    """Run one case in this process (the `one` command; tests pass a scripted agent)."""
    photos, cases = load_cases(cases_path)
    case = next(c for c in cases if c["id"] == case_id)
    from agent_tools import deliver
    deliver.INDEX = out / "index.jsonl"                 # keep test runs out of runs/index.jsonl
    if agent is None:
        import agent as agent_mod
        agent = agent_mod.LevelingAgent(export=())
        agent.client = agent.client.with_options(max_retries=6, timeout=600)
    run_dir = out / case_id
    run_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"case": case_id, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        if case.get("revise_of"):
            base = out / case["revise_of"]
            if not (base / "trace.json").exists():
                raise RuntimeError(f"the base run {case['revise_of']} is missing")
            agent.revise(base, case["instruction"], run_dir=run_dir)
        else:
            ref = case.get("reference")
            agent.run(str(photo_path(photos, case["photo"])), case["instruction"], run_dir=run_dir,
                      reference=str(photo_path(photos, ref)) if ref else None)
        meta["ok"] = True
    except Exception as exc:                                   # noqa: BLE001
        meta.update(ok=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    meta["seconds"] = round(time.time() - t0, 1)
    (run_dir / "case_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def _select(cases: list[dict], only: str | None) -> list[dict]:
    if not only:
        return list(cases)
    want = {x.strip() for x in only.split(",") if x.strip()}
    unknown = want - {c["id"] for c in cases}
    if unknown:
        raise SystemExit(f"unknown case ids: {', '.join(sorted(unknown))}")
    want |= {c["revise_of"] for c in cases if c["id"] in want and c.get("revise_of")}
    return [c for c in cases if c["id"] in want]


def run_cases(out: Path, cases_path: Path, only: str | None, workers: int, timeout: int) -> None:
    photos, cases = load_cases(cases_path)
    problems = check_cases(photos, cases)
    if problems:
        raise SystemExit("fix the case file first:\n  " + "\n  ".join(problems))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cases_path, out / "cases.json")               # the labels this run started with
    wanted = _select(cases, only)
    done = {c["id"] for c in wanted if (out / c["id"] / "trace.json").exists()}
    todo = [c for c in wanted if c["id"] not in done]
    failed: set[str] = set()
    running: dict[str, tuple] = {}
    print(f"{len(todo)} case(s) to run, {len(done)} already done -> {out}", flush=True)
    while todo or running:
        for c in list(todo):
            if len(running) >= workers:
                break
            base = c.get("revise_of")
            if base and base not in done:
                if base in failed or not any(t["id"] == base for t in todo) and base not in running:
                    todo.remove(c)
                    failed.add(c["id"])
                    print(f"[skip] {c['id']}: base {base} failed", flush=True)
                continue
            run_dir = out / c["id"]
            if run_dir.exists():
                shutil.rmtree(run_dir)                          # a half-finished earlier attempt
            run_dir.mkdir(parents=True)
            todo.remove(c)
            need = c.get("needs_base")
            if base and need:
                base_res = (_read_json(out / base / "trace.json") or {}).get("result") or {}
                if not base_res.get(need):
                    (run_dir / "case_meta.json").write_text(json.dumps(
                        {"case": c["id"], "skipped": f"上一版（{base}）没有 {need}，这条修改意见不适用"},
                        ensure_ascii=False), encoding="utf-8")
                    done.add(c["id"])
                    print(f"[n/a ] {c['id']}: base has no {need}", flush=True)
                    continue
            log = open(run_dir / "run.log", "w", encoding="utf-8")
            cmd = [sys.executable, str(Path(__file__).resolve()), "one", c["id"], "--out", str(out),
                   "--cases", str(cases_path)]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            running[c["id"]] = (proc, time.time(), log)
            print(f"[run ] {c['id']}", flush=True)
        for cid, (proc, t0, log) in list(running.items()):
            rc = proc.poll()
            if rc is None and time.time() - t0 > timeout:
                proc.kill()
                rc = "timeout"
            if rc is None:
                continue
            log.close()
            del running[cid]
            ok = (out / cid / "trace.json").exists()
            (done if ok else failed).add(cid)
            meta = _read_json(out / cid / "case_meta.json") or {}
            print(f"[{'done' if ok else 'FAIL'}] {cid} {time.time() - t0:.0f}s"
                  + ("" if ok else f" {meta.get('error') or rc}"), flush=True)
        time.sleep(2)


def score_dir(out: Path, cases_path: str | Path = CASES, pages: bool = True) -> tuple[list[dict], dict]:
    """Score every case that has a folder in `out`; write results.json, report.html and trace pages."""
    _, cases = load_cases(cases_path)
    rows = []
    for c in cases:
        run_dir = out / c["id"]
        if not run_dir.exists():
            continue
        base_dir = out / c["revise_of"] if c.get("revise_of") else None
        r = score_case(c, run_dir, base_dir)
        rows.append(r)
        if pages and (run_dir / "trace.json").exists():
            labelled = [({"pass": "ok", "fail": "fail", "na": "none"}[k["status"]],
                         f"[{SRC_LABEL[k['src']]}] {k['rule']}" + (f" — {k['note']}" if k["note"] else "")
                         + ("（第一轮后补充）" if k.get("added") else ""),
                         k["detail"]) for k in r["checks"]]
            V.render(run_dir, labelled=labelled,
                     labelled_note=f"用例 {c['id']}：{c['instruction']}（✓ 通过，✗ 没通过，– 不适用）")
    s = summarize(rows)
    (out / "results.json").write_text(json.dumps({"summary": s, "cases": rows}, ensure_ascii=False, indent=1,
                                                 default=str), encoding="utf-8")
    write_report(out, rows, s)
    return rows, s


def _strip_paths(v, roots: list[str]):
    """Local folders out of every string (also inside JSON-encoded argument strings)."""
    if isinstance(v, str):
        for r in roots:
            for form in (r.replace("\\", "\\\\"), r, r.replace("\\", "/")):
                for sep in ("\\\\", "\\", "/"):
                    v = v.replace(form + sep, "")
                v = v.replace(form, ".")
        return v
    if isinstance(v, list):
        return [_strip_paths(x, roots) for x in v]
    if isinstance(v, dict):
        return {k: _strip_paths(x, roots) for k, x in v.items()}
    return v


def export(out: Path, dest: Path, extra_roots: tuple[str, ...] = ()) -> list[Path]:
    """Publishable copy of a scored run: results.json and every case's trace.json, with no pictures
    and no local folders (paths become relative to the project)."""
    roots = sorted({str(ROOT), *extra_roots}, key=len, reverse=True)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    data = _read_json(out / "results.json")
    if data is None:
        raise SystemExit(f"score {out} first")
    for r in data["cases"]:
        src = Path(r["run_dir"]) / "trace.json"
        r["run_dir"] = r["id"]
        trace = _read_json(src)
        if trace is not None:
            (dest / "traces").mkdir(exist_ok=True)
            p = dest / "traces" / f"{r['id']}.json"
            p.write_text(json.dumps(_strip_paths(trace, roots), ensure_ascii=False, indent=1, default=str),
                         encoding="utf-8")
            written.append(p)
    p = dest / "results.json"
    p.write_text(json.dumps(_strip_paths(data, roots), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    written.append(p)
    leaks = [str(w) for w in written if any(m in w.read_text(encoding="utf-8")
                                            for m in (str(Path.home()), Path.home().name + "\\", "Users\\\\"))]
    if leaks:
        raise SystemExit("local paths left in: " + ", ".join(leaks))
    return written


def print_summary(rows: list[dict], s: dict, out: Path) -> None:
    print(f"\n{s['passed']}/{s['scored']} cases fully right ({s['errors']} not finished, {s['skipped']} n/a)")
    for k, v in s["by_kind"].items():
        print(f"  {k:8s} {_pct(v):>5s}  ({v['pass']}/{v['pass'] + v['fail']})")
    for k, v in s["by_src"].items():
        print(f"  src {k:7s} {_pct(v):>5s}  ({v['pass']}/{v['pass'] + v['fail']})")
    print(f"  tokens in {s['prompt_tokens']:,}  out {s['completion_tokens']:,}")
    for r in rows:
        bad = [c["rule"] for c in r.get("checks", []) if c["status"] == "fail"]
        print(f"  {'OK  ' if r['status'] == 'pass' else r['status'].upper()[:4]:4s} {r['id']}"
              + (f"  <- {'; '.join(bad)}" if bad else "") + (f"  <- {r.get('error')}" if r.get("error") else ""))
    print(out / "report.html")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Tool-choice test set for the photo agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate the case file (no model calls)")
    c.add_argument("--cases", default=str(CASES))
    r = sub.add_parser("run", help="run cases (model calls), then score")
    r.add_argument("--cases", default=str(CASES))
    r.add_argument("--only", help="comma-separated case ids")
    r.add_argument("--out", help="output folder (default runs/eval_tool_choice_<time>)")
    r.add_argument("--resume", help="an earlier output folder: run only its missing cases")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--timeout", type=int, default=2400, help="seconds per case")
    s = sub.add_parser("score", help="score an output folder again and rewrite its report")
    s.add_argument("out")
    s.add_argument("--cases", default=str(CASES))
    s.add_argument("--no-pages", action="store_true", help="skip the per-case trace pages")
    o = sub.add_parser("one", help="(internal) run one case in this process")
    o.add_argument("case")
    o.add_argument("--out", required=True)
    o.add_argument("--cases", default=str(CASES))
    x = sub.add_parser("export", help="publishable copy of a scored run: results and traces, no pictures or local paths")
    x.add_argument("out")
    x.add_argument("dest", help="e.g. evals/results/tool_choice_<date>")
    a = ap.parse_args()

    if a.cmd == "export":
        written = export(Path(a.out).resolve(), Path(a.dest).resolve())
        print(f"{len(written)} files -> {a.dest}")
        return

    if a.cmd == "check":
        photos, cases = load_cases(a.cases)
        problems = check_cases(photos, cases)
        print("\n".join(problems) if problems else f"{len(cases)} cases, {sum(len(x['checks']) for x in cases)} checks: OK")
        sys.exit(1 if problems else 0)
    if a.cmd == "one":
        meta = run_one(a.case, Path(a.out), a.cases)
        print(json.dumps(meta, ensure_ascii=False))
        sys.exit(0 if meta.get("ok") else 1)
    if a.cmd == "run":
        out = Path(a.resume or a.out or ROOT / "runs" / f"eval_tool_choice_{time.strftime('%Y%m%d_%H%M%S')}")
        run_cases(out.resolve(), Path(a.cases).resolve(), a.only, a.workers, a.timeout)
    else:
        out = Path(a.out).resolve()
    rows, summ = score_dir(out, a.cases, pages=not getattr(a, "no_pages", False))
    print_summary(rows, summ, out)


if __name__ == "__main__":
    main()
