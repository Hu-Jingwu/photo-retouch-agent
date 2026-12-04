"""Show an agent run's trace.json as one HTML page.

For every step: what the model said, which tools it chose with which arguments, what came back and
the pictures the tools returned. On top: the tool path, and automatic checks of the tool choices
against the request (asked for blur but never blurred, blurred without analyze_depth first, ...).

    python scripts/view_trace.py runs/<photo>_<time>          # writes runs/<run>/trace.html
    python scripts/view_trace.py runs/<run> --open            # and opens it in the browser

Thumbnails are embedded, so the page is one file. It also reads the research copy's traces.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import webbrowser
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:                       # thumbnails are optional
    cv2 = None

STAGE = {
    "estimate_tilt": "level", "apply_rotation": "level", "check_level": "level",
    "propose_crops": "crop", "apply_crop": "crop",
    "analyze_color": "color", "preview_variants": "color", "preview_looks": "color",
    "render_adjustments": "color", "apply_color": "color", "match_reference": "color",
    "suggest_styles": "color", "apply_style": "color",
    "detect_people": "people", "preview_retouch": "people", "apply_retouch": "people",
    "beauty_retouch": "beauty",
    "analyze_depth": "blur", "apply_background_blur": "blur",
}
ORDER = ["level", "crop", "color", "people", "beauty", "blur"]
LABEL = {"level": "拉平", "crop": "裁切", "color": "调色", "people": "人像", "beauty": "美颜",
         "blur": "虚化", "other": "其他"}
# arguments the agent's code overwrites (agent._call_tool): the model's value has no effect
PINNED = {"image_path", "output_path", "overlay_path", "sheet_path", "contact_sheet_path", "preview_path",
          "valid_rect"}
IMAGE_KEYS = ("overlay_path", "contact_sheet_path", "sheet_path", "preview_path")
# call limits the system prompt sets ("at most 2 rotations", "at most 2 more renders", ...)
APPLY_LIMIT = {"apply_rotation": 2, "apply_crop": 2, "render_adjustments": 3, "beauty_retouch": 2,
               "apply_background_blur": 2}

# what the user may ask for -> words that ask for it (heuristic, both languages)
REQUESTS = [
    ("美颜 beauty_retouch", ("美颜", "写真", "精修", "网红", "口红", "立体", "瘦脸", "beauty", "lipstick",
                            "contour"), "beauty"),
    ("背景虚化 apply_background_blur", ("虚化", "bokeh", "background blur", "blur the background"), "blur"),
    ("衣服褶皱 clothes_smooth", ("褶皱", "衣服皱", "wrinkle"), "wrinkles"),
    ("口红颜色 lip_shade", ("豆沙", "橘色", "正红", "莓果", "rose", "coral", "berry", "red lip"), "shade"),
    ("样片 match_reference", ("样片", "sample photo", "reference"), "reference"),
    ("风格 style / look", ("风格", "style", "胶片", "film", "velvia", "蓝调", "夜景", "街景", "婚礼", "春", "夏",
                          "秋", "冬", "电影"), "style"),
]


# --------------------------------------------------------------------------- #
# Reading the trace
# --------------------------------------------------------------------------- #
def load(run: str | Path) -> tuple[Path, dict]:
    run = Path(run)
    path = run if run.suffix == ".json" else run / "trace.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _args(call: dict) -> dict:
    try:
        a = json.loads(call.get("arguments") or "{}")
        return a if isinstance(a, dict) else {"_": a}
    except json.JSONDecodeError:
        return {"_unparsed": call.get("arguments")}


def calls_of(trace: list[dict]) -> list[dict]:
    """Every tool call in order: step, name, args, result."""
    out = []
    for s in trace:
        results = s.get("results") or []
        for i, c in enumerate(s.get("tool_calls") or []):
            out.append({"step": s.get("step"), "name": c.get("name"), "args": _args(c),
                        "result": results[i] if i < len(results) and isinstance(results[i], dict) else {}})
    return out


def _done(feature: str, calls: list[dict]) -> bool:
    names = [c["name"] for c in calls]
    if feature == "beauty":
        return "beauty_retouch" in names
    if feature == "blur":
        return "apply_background_blur" in names
    if feature == "wrinkles":
        return any(c["name"] == "apply_retouch" and ((c["args"].get("params") or {}).get("clothes_smooth") or 0) > 0
                   for c in calls)
    if feature == "shade":
        return any(c["name"] == "beauty_retouch" and c["args"].get("lip_shade") for c in calls)
    if feature == "reference":
        return "match_reference" in names
    if feature == "style":
        return any(n in ("apply_style", "suggest_styles", "preview_looks") for n in names) or any(
            c["name"] == "apply_color" and c["args"].get("recipe") for c in calls)
    return False


NEGATIONS = ("不要", "不用", "别", "无需", "不需要", "不想", "不必", "去掉", "取消", "no ", "not ", "don't ",
             "dont ", "without ", "never ")
DEGREE = ("太", "过", "那么", "too ", "so ")        # 不要太强的美颜 still asks for beauty


def mention(text: str, words) -> str | None:
    """'asked' if one of the words appears without a negation just before it, 'refused' if every
    mention is negated (不要虚化, 背景也不要虚化, don't slim), None if none appears. A heuristic."""
    low, hits = text.lower(), []
    for w in words:
        w, start = w.lower(), 0
        while (i := low.find(w, start)) >= 0:
            seg = re.split(r"[，,。.;；!！?？\n]", low[max(0, i - 8):i])[-1]
            neg = max((seg.rfind(n) for n in NEGATIONS), default=-1)
            hits.append(neg >= 0 and not any(d in seg[neg:] for d in DEGREE))
            start = i + len(w)
    if not hits:
        return None
    return "refused" if all(hits) else "asked"


def check_rules(result: dict, calls: list[dict], trace: list[dict] | None = None) -> list[tuple[str, str, str]]:
    """(status, rule, detail) rows; status is ok / warn / fail / none (not asked, not done)."""
    return request_rules(result, calls) + process_rules(result, calls, trace)


def request_rules(result: dict, calls: list[dict]) -> list[tuple[str, str, str]]:
    """Does what it did match what the instruction's words ask for (keyword heuristic)?"""
    rows: list[tuple[str, str, str]] = []
    revise = bool(result.get("revised_from"))
    text = (result.get("feedback") if revise else result.get("instruction")) or ""
    for rule, words, feature in REQUESTS:
        said = mention(text, words)
        done = _done(feature, calls)
        if said == "asked":
            rows.append(("ok", rule, "要求了，也做了") if done else
                        ("fail", rule, "要求了，但没做" + ("（修改轮只看这次的反馈）" if revise else "")))
        elif said == "refused":
            rows.append(("fail", rule, "说了不要，却做了") if done else ("ok", rule, "说了不要，也没做"))
        elif done:
            rows.append(("warn" if feature == "style" else "fail", rule, "没要求，却做了"))
        else:
            rows.append(("none", rule, "没要求，也没做"))
    return rows


def process_rules(result: dict, calls: list[dict], trace: list[dict] | None = None) -> list[tuple[str, str, str]]:
    """Workflow order, call limits, tool errors, nudges and the final answer: the same for every run.
    `trace` (the run's steps) tells the two kinds of nudge apart; without it they are counted together."""
    rows: list[tuple[str, str, str]] = []
    revise = bool(result.get("revised_from"))
    names = [c["name"] for c in calls]

    def first(n):
        return names.index(n) if n in names else None

    if "apply_background_blur" in names:
        d, b = first("analyze_depth"), first("apply_background_blur")
        if d is not None and d < b:
            rows.append(("ok", "虚化前先 analyze_depth", "先判断了景深"))
        elif revise:       # the previous decisions in the revision prompt carry the earlier verdict
            rows.append(("ok", "虚化前先 analyze_depth", "修改轮：沿用上一版的景深判断"))
        else:
            rows.append(("fail", "虚化前先 analyze_depth", "没判断景深就虚化"))
    for i, n in enumerate(names):
        if n == "apply_rotation":
            later = names[i + 1:]
            nxt = next((m for m in later if STAGE.get(m) != "level"), None)
            ok = "check_level" in later[: later.index(nxt)] if nxt in later else "check_level" in later
            rows.append(("ok" if ok else "warn", "旋转后用 check_level 复查",
                         f"第 {calls[i]['step']} 步的旋转" + ("复查了" if ok else "没有复查")))
    if "apply_color" in names:
        ok = first("render_adjustments") is not None and first("render_adjustments") < first("apply_color")
        rows.append(("ok" if ok else "warn", "调色先 render_adjustments 预览", "预览过" if ok else "没预览就应用"))
    for n in ("apply_retouch", "beauty_retouch"):
        if n in names and not revise:
            ok = first("detect_people") is not None and first("detect_people") < first(n)
            rows.append(("ok" if ok else "warn", f"{n} 前先 detect_people", "找过人" if ok else "没找人就修人像"))

    # 3. stage order (a first run goes forward; a revision may legitimately go back)
    if not revise:
        top, back = -1, []
        for c in calls:
            st = STAGE.get(c["name"])
            if st is None:
                continue
            k = ORDER.index(st)
            if k < top:
                back.append(f"第 {c['step']} 步 {c['name']}（{LABEL[st]}，已经做到{LABEL[ORDER[top]]}）")
            top = max(top, k)
        rows.append(("warn" if back else "ok", "阶段顺序 拉平→裁切→调色→人像→美颜→虚化",
                     "；".join(back) if back else "一直往前"))

    # 4. repeats, errors, nudges, final answer
    for n, lim in APPLY_LIMIT.items():
        k = names.count(n)
        if k > lim:
            rows.append(("warn", f"{n} 最多 {lim} 次", f"调用了 {k} 次"))
    errs = [f"第 {c['step']} 步 {c['name']}: {str(c['result'].get('error'))[:120]}" for c in calls
            if c["result"].get("error")]
    rows.append(("fail" if errs else "ok", "工具报错", "；".join(errs) if errs else "没有"))
    unknown = [c for c in calls if c["name"] not in STAGE]
    if unknown:
        rows.append(("warn", "不认识的工具", "、".join(sorted({c["name"] for c in unknown}))))
    # agent.py sends two different reminders: before any tool call the model answered in prose instead
    # of acting; after tool calls its final JSON did not parse
    prose = bad_json = 0
    acted = False
    for s in trace or []:
        if s.get("nudged"):
            if acted:
                bad_json += 1
            else:
                prose += 1
        acted = acted or bool(s.get("tool_calls"))
    if prose:
        rows.append(("warn", "没调用工具就回答，被提醒", f"{prose} 次"))
    if bad_json:
        rows.append(("warn", "最后的 JSON 没解析出来，被提醒重写", f"{bad_json} 次"))
    if result.get("nudges") and not (prose or bad_json):
        rows.append(("warn", "回答不合格，被提醒", f"{result['nudges']} 次"))
    if result.get("decision") in (None, "unknown"):
        rows.append(("fail", "最后的 JSON 结论", "没有解析出来"))
    return rows


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
_thumbs: dict[tuple[str, int], str | None] = {}


def thumb(path: str | None, max_side: int = 1100) -> str | None:
    """A small embedded JPEG of an image file (any bit depth), or None."""
    if not path or cv2 is None:
        return None
    if (path, max_side) in _thumbs:
        return _thumbs[(path, max_side)]
    p, out = Path(path), None
    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.dtype == np.uint16:
                img = (img // 257).astype(np.uint8)
            elif img.dtype != np.uint8:
                img = np.clip(img.astype(np.float32) * 255, 0, 255).astype(np.uint8)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[..., :3]
            h, w = img.shape[:2]
            k = max_side / max(h, w)
            if k < 1:
                img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                out = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    _thumbs[(path, max_side)] = out
    return out


def _e(x) -> str:
    return html.escape(str(x))


def _n(x) -> str:
    return f"{x:,}" if isinstance(x, (int, float)) else "?"


def _short(v):
    """Paths as file names; everything else as is."""
    if isinstance(v, str) and ("\\" in v or "/" in v) and Path(v).suffix:
        return Path(v).name
    return v


def _figure(path: str, caption: str) -> str:
    src = thumb(path)
    if not src:
        return f'<div class="missing">{_e(caption)}：{_e(Path(path).name)}（无法预览）</div>'
    try:
        href = Path(path).resolve().as_uri()
    except ValueError:
        href = src
    return (f'<figure><a href="{_e(href)}" target="_blank"><img loading="lazy" src="{src}" alt="{_e(caption)}"></a>'
            f'<figcaption>{_e(caption)} · {_e(Path(path).name)}</figcaption></figure>')


def _chip(name: str, step=None, flag: str = "") -> str:
    st = STAGE.get(name, "other")
    lead = f"<b>{_e(step)}</b> " if step is not None else ""
    return f'<span class="chip s-{st} {flag}" title="{_e(LABEL[st])}">{lead}{_e(name)}</span>'


def _flag(res: dict) -> str:
    if res.get("error"):
        return "err"
    if res.get("checks_failed") or res.get("status") in ("fail", "failed"):
        return "warnc"
    return ""


def _args_html(args: dict) -> str:
    if not args:
        return '<div class="muted">（无参数）</div>'
    rows = []
    for k, v in args.items():
        pinned = k in PINNED
        val = json.dumps(_short(v), ensure_ascii=False, indent=1) if isinstance(v, (dict, list)) else _short(v)
        rows.append(f'<tr class="{"pinned" if pinned else ""}"><th>{_e(k)}</th><td><pre>{_e(val)}</pre>'
                    + ('<span class="tag">代码会改写</span>' if pinned else "") + "</td></tr>")
    return '<table class="kv">' + "".join(rows) + "</table>"


def _result_html(name: str, res: dict) -> str:
    if not res:
        return '<div class="muted">（没有结果）</div>'
    if res.get("error"):
        return f'<div class="error">报错：{_e(res["error"])}</div>'
    simple = [(k, v) for k, v in res.items()
              if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 80 and not k.endswith("_path"))]
    parts = []
    if simple:
        parts.append('<table class="kv">' + "".join(
            f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in simple[:14]) + "</table>")
    checks = res.get("checks")
    if isinstance(checks, list) and checks and isinstance(checks[0], dict):
        bad = [c for c in checks if c.get("status") not in ("pass", "ok", True)]
        parts.append(f'<div class="checks">检查：{len(checks) - len(bad)}/{len(checks)} 通过'
                     + "".join(f'<div class="bad">✗ {_e(c.get("rule"))}：{_e(c.get("detail", ""))} '
                               f'（{_e(c.get("value", ""))}）</div>' for c in bad) + "</div>")
    failed = res.get("checks_failed")
    if failed:
        parts.append('<div class="checks">' + "".join(
            f'<div class="bad">✗ {_e(c.get("rule") if isinstance(c, dict) else c)}'
            + (f'：{_e(c.get("detail", ""))}（{_e(c.get("value", ""))}）' if isinstance(c, dict) else "")
            + "</div>" for c in failed) + "</div>")
    parts.append("<details><summary>完整结果 JSON</summary><pre>"
                  + _e(json.dumps(res, ensure_ascii=False, indent=1, default=str)) + "</pre></details>")
    return "".join(parts)


def _images(name: str, res: dict) -> list[tuple[str, str]]:
    out = [(res[k], k.replace("_path", "")) for k in IMAGE_KEYS if isinstance(res.get(k), str)]
    if name == "apply_rotation" and isinstance(res.get("output_path"), str):
        out.append((res["output_path"], "leveled"))
    return out


def _rule_rows(rules) -> str:
    sym = {"ok": "✓", "warn": "!", "fail": "✗", "none": "–"}
    return "".join(f'<tr class="r-{s}"><td class="st">{sym[s]}</td><td>{_e(rule)}</td><td>{_e(detail)}</td></tr>'
                   for s, rule, detail in rules)


def render(run: str | Path, out: str | Path | None = None, labelled: list | None = None,
           labelled_note: str = "") -> Path:
    """Write the page. `labelled`: (status, rule, detail) rows from a labelled test case
    (evals/tool_choice.py), shown above the keyword heuristic."""
    path, d = load(run)
    result, state, trace = d.get("result") or {}, d.get("state") or {}, d.get("trace") or []
    settings = d.get("settings") or {}
    calls = calls_of(trace)
    rules = check_rules({**settings, **result}, calls, trace)
    instruction = result.get("instruction") or settings.get("instruction") or "（默认指令）"
    usage = result.get("usage") or {}
    if not usage and trace and isinstance(trace[0].get("usage"), dict):
        usage = {k: sum((s.get("usage") or {}).get(k) or 0 for s in trace)
                 for k in ("prompt_tokens", "completion_tokens")}
    seconds = sum(s.get("seconds") or 0 for s in trace)

    meta = [("照片", Path(result.get("image") or "?").name), ("指令", instruction)]
    if result.get("feedback"):
        meta += [("修改意见", result["feedback"]), ("改自", Path(result.get("revised_from", "")).name)]
    meta += [("模型", result.get("model") or settings.get("model") or "?"),
             ("步数 / 工具调用", f"{len(trace)} / {len(calls)}"),
             ("输入 / 输出 token", f"{_n(usage.get('prompt_tokens'))} / {_n(usage.get('completion_tokens'))}")]
    if seconds:
        meta.append(("耗时", f"{seconds:.0f} 秒"))

    counts = {s: sum(r[0] == s for r in rules) for s in ("ok", "warn", "fail")}
    final_img = state.get("preview_path") or result.get("preview_path")
    before_after = "".join(f for f in (
        _figure(result["image"], "原图") if result.get("image") else "",
        _figure(final_img, "成片") if final_img else "") if f)

    path_chips = "".join(_chip(c["name"], c["step"], _flag(c["result"])) for c in calls)
    rule_rows = _rule_rows(rules)
    labelled_html = ""
    if labelled:
        lc = {s: sum(r[0] == s for r in labelled) for s in ("ok", "fail")}
        labelled_html = (f'<h2>测评用例的标注检查 <small>✓ {lc["ok"]} · ✗ {lc["fail"]}</small></h2>'
                         f'<p class="muted">{_e(labelled_note)}</p><table class="rules">{_rule_rows(labelled)}</table>')

    steps_html = []
    for s in trace:
        sc = [c for c in calls if c["step"] == s.get("step")]
        ptok = s.get("prompt_tokens") or (s.get("usage") or {}).get("prompt_tokens")
        head = (f'<h3>第 {_e(s.get("step"))} 步</h3>'
                + "".join(_chip(c["name"], None, _flag(c["result"])) for c in sc)
                + (f'<span class="ptok">上下文 {_n(ptok)} token</span>' if ptok else "")
                + ('<span class="tag nudge">被提醒</span>' if s.get("nudged") else ""))
        said = (s.get("assistant") or "").strip()
        body = [f'<div class="said"><div class="lbl">模型说</div><p>{_e(said)}</p></div>' if said else
                '<div class="said muted">（模型没写文字，直接调用工具）</div>']
        for c in sc:
            figs = "".join(_figure(p, cap) for p, cap in _images(c["name"], c["result"]))
            body.append(f'<div class="call"><div class="lbl">{_chip(c["name"])} 的参数（模型选的）</div>'
                        f'{_args_html(c["args"])}<div class="lbl">返回</div>{_result_html(c["name"], c["result"])}'
                        + (f'<div class="figs">{figs}</div>' if figs else "") + "</div>")
        if not sc and said:
            body.append('<div class="muted">没有调用工具：这是最后的回答（或被提醒后继续）。</div>')
        steps_html.append(f'<section class="step">{"".join([head] + body)}</section>')

    title = f"轨迹 · {path.parent.name}"
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{_e(title)}</title>
<style>{CSS}</style></head><body><main>
<h1>{_e(title)}</h1>
<p class="muted">怎么读：模型每一步先写一句话，再选工具和参数；代码执行工具，把数字和图返回给它；它看完再选下一步。
灰色的路径参数由代码固定，模型真正决定的是其余参数。</p>
<table class="meta">{"".join(f"<tr><th>{_e(k)}</th><td>{_e(v)}</td></tr>" for k, v in meta)}</table>
<div class="figs ba">{before_after}</div>
<h2>工具路径</h2><div class="path">{path_chips or '<span class="muted">没有调用工具</span>'}</div>
<div class="legend">{"".join(f'<span class="chip s-{s}">{LABEL[s]}</span>' for s in ORDER)}
<span class="chip err">报错</span><span class="chip warnc">检查没过</span></div>
{labelled_html}
<h2>工具选择检查 <small>✓ {counts['ok']} · ! {counts['warn']} · ✗ {counts['fail']}</small></h2>
<p class="muted">按指令里的关键词判断用户要了什么（启发式，“不要虚化”这类否定也算上了），再对照实际调用的工具和工作流顺序。</p>
<table class="rules">{rule_rows}</table>
<h2>每一步</h2>{"".join(steps_html)}
</main></body></html>"""
    out = Path(out) if out else path.parent / "trace.html"
    out.write_text(page, encoding="utf-8")
    return out


CSS = """
:root{--bg:#fafaf9;--card:#fff;--fg:#1c1917;--muted:#78716c;--line:#e7e5e4;--ok:#15803d;--warn:#b45309;--fail:#b91c1c;
--level:#2563eb;--crop:#0d9488;--color:#d97706;--people:#7c3aed;--beauty:#db2777;--blur:#475569;--other:#a8a29e}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--card:#292524;--fg:#f5f5f4;--muted:#a8a29e;--line:#44403c;
--ok:#4ade80;--warn:#fbbf24;--fail:#f87171}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 6px}
h2{font-size:17px;margin:28px 0 8px}h2 small{font-weight:400;color:var(--muted);margin-left:8px}
h3{font-size:15px;margin:0 8px 0 0;display:inline}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%}th,td{text-align:left;vertical-align:top;padding:4px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:500;white-space:nowrap;width:1%}
.meta td{word-break:break-word}pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12.5px/1.45 ui-monospace,Consolas,monospace}
.chip{display:inline-block;margin:2px 4px 2px 0;padding:1px 8px;border-radius:10px;font-size:12.5px;color:#fff;background:var(--other)}
.chip b{opacity:.8;margin-right:2px}.s-level{background:var(--level)}.s-crop{background:var(--crop)}.s-color{background:var(--color)}
.s-people{background:var(--people)}.s-beauty{background:var(--beauty)}.s-blur{background:var(--blur)}
.chip.err{outline:2px solid var(--fail);outline-offset:1px}.chip.warnc{outline:2px dashed var(--warn);outline-offset:1px}
.legend .chip.err,.legend .chip.warnc{background:transparent;color:var(--fg)}
.path{line-height:2}.legend{margin-top:6px}
.rules td.st{width:1%;font-weight:700;text-align:center}.r-ok td.st{color:var(--ok)}.r-warn td.st{color:var(--warn)}
.r-fail td.st{color:var(--fail)}.r-fail td{background:color-mix(in srgb,var(--fail) 8%,transparent)}
.r-none td{color:var(--muted)}
.step{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
.ptok{float:right;color:var(--muted);font-size:12.5px}.said p{margin:2px 0 8px;white-space:pre-wrap}
.lbl{font-size:12px;color:var(--muted);margin:8px 0 2px}.call{border-top:1px dashed var(--line);margin-top:6px}
.kv th{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}.pinned td,.pinned th{opacity:.5}
.tag{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:6px;padding:0 5px;margin-left:6px;color:var(--muted)}
.tag.nudge{color:var(--warn);border-color:var(--warn)}
.checks{margin:6px 0}.bad{color:var(--fail);font-size:13.5px}.error{color:var(--fail);font-weight:600;margin:4px 0}
details summary{cursor:pointer;color:var(--muted);font-size:12.5px;margin-top:6px}
.figs{display:flex;flex-wrap:wrap;gap:10px;margin-top:8px}figure{margin:0;flex:0 1 640px;max-width:100%}
figure img{width:100%;height:auto;max-height:520px;object-fit:contain;object-position:left;border-radius:6px;
border:1px solid var(--line);display:block}
.ba figure{flex:0 1 auto}.ba img{width:auto;max-width:100%;max-height:360px}
figcaption{font-size:12px;color:var(--muted);margin-top:2px}.missing{font-size:12.5px;color:var(--muted)}
"""


def main() -> None:
    import sys
    ap = argparse.ArgumentParser(description="Show an agent run's trace as an HTML page")
    ap.add_argument("runs", nargs="+", help="run folders (or trace.json files)")
    ap.add_argument("--out", help="output file (one run only); default <run>/trace.html")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for r in a.runs:
        page = render(r, a.out if len(a.runs) == 1 else None)
        print(page)
        if a.open:
            webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
