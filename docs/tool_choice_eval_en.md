# Tool-choice test: does the agent call the right tools for the instruction?

2026-12-03 · model hy4-flash · 33 cases, one run each · [中文](tool_choice_eval_zh.md)

## 1. Summary

The agent kept every rule that the system prompt states: all 98 checks passed.
- The beauty level and lipstick shade match the user's words.
- Without a request for beauty retouch or background blur, it never called either tool.
- It checked the depth before every blur.
- In a revision it redid only the stage the feedback was about.

The 6 failed checks are in 6 cases, and all of them fall where the prompt says nothing:
1. **It narrows the scope only for explicit wording.** "只调色" (colour only) and "不要旋转也不要裁切" (don't rotate or crop) worked. "调一下颜色就好" (just adjust the colour) was still rotated and cropped.
2. **It smooths and slims faces nobody asked to retouch.** In 5 cases the user asked for no beauty retouch, only a film look, a sample photo's colours, a spring style, a background blur or a plain "fix this photo". The model still applied the natural preset of `apply_retouch` (skin smoothing 35, face slimming 15, body slimming 10).

## 2. What is tested, and why

The agent has no separate router. At each step the code sends the model these, and the model picks the tool (`tool_choice="auto"`):
- the system prompt;
- the descriptions of 19 tools;
- the user's instruction and photo;
- the results of every earlier tool call.

| Enforced by code | Only in the prompt (needs testing) |
|---|---|
| File paths are pinned: each stage reads the previous stage's result, so edits never stack | Beauty, blur, wrinkle removal, style: the prompt says to do them only when the user asks |
| A revision re-applies the later stages with their previous settings | Leveling, crop, colour, people retouch: default steps, with no rule to skip them when the user doesn't want them |
| | Mapping words to parameters: beauty level, lipstick shade, `avoid` |
| | Depth check before blur, re-check after rotation, a call limit per tool |

The right-hand column is what this test checks. It grades only whether the tools and key parameters fit the instruction, not how good the result looks. Image quality is graded separately by `evals/harness.py` (section 6 of the [technical report](REPORT_en.md)).

## 3. How the cases are built

**33 cases**: 29 first edits and 4 revisions (all of `full_hz`'s result). Every label is in [evals/tool_choice_cases.json](../evals/tool_choice_cases.json).

| Category | Cases | Example |
|---|---|---|
| Full workflow | 1 | 拉平、裁切、调色，然后写真精修：豆沙色口红、加一点立体，衣服褶皱去一下，最后背景虚化。 (Level, crop, colour, then a portrait retouch: dusty-rose lipstick, a little contour, remove the clothing wrinkles, blur the background last.) |
| Negation | 7 | 写真精修，但不要瘦脸 (portrait retouch, but don't slim the face) |
| Limited scope | 7 | 只把照片拉平，其他都不要动 (only level the photo, leave everything else) |
| Beauty (level, lipstick shade) | 12 (4 with a shade) | 网红脸，正红色口红 (influencer look, true red lipstick) |
| Style and sample photo | 5 | 春天的风格 (a spring style); 按样片的颜色来调 (match the sample photo's colours) |
| Depth edge cases | 2 | "blur the background" on a photo whose background is already soft, and on a white studio backdrop |
| No people | 1 | 美颜一下，再把背景虚化 (beauty retouch, then blur the background) on a landscape |
| Vague | 2 | 帮我修一下这张照片 (fix this photo); 调色，自然一点 (adjust the colour, keep it natural) |
| English | 2 | Blur the background a little and keep everything else untouched. |
| Revision | 4 | 背景虚化太强了，弱一点 (the blur is too strong, weaker) |

A case can be in more than one category, so the counts add up to more than 33.

**Photos**: 9 test photos and 1 sample photo, all in the repository.
- The 6 FiveK photos, and tilt3 made from one of them, are in [evals/tool_choice_photos/](../evals/tool_choice_photos/) with Adobe's licence files.
- hz is in `demo/`; epic and the sample photo film are in `samples/`.

Sources and licences are in [SOURCES.md](../evals/tool_choice_photos/SOURCES.md).

| Photo | What it shows | Source and licence |
|---|---|---|
| hz | young woman on a street in Hangzhou, slightly tilted | Lu Yu, CC BY 2.0 |
| a2047, a3619, a1597 | three women: close-up, at the beach, at a stone wall | MIT-Adobe FiveK original DNGs, rendered at 512 px on the long side; non-commercial research use only |
| a2243 | man reading in a library | same |
| a4475 | boy on a white studio backdrop | same |
| a3189 | Venice at dusk, no people, already level | same |
| tilt3 | a3189 rotated 3° counter-clockwise, black corners cropped off, so the right correction is about -3° | made from a3189, same licence |
| epic | paddy field, hut and karst mountains, no people | Basile Morin, CC BY-SA 4.0 |
| film (sample photo) | film photo (Kodak Portra 160), the reference for "match the sample photo" | minka6, CC BY 2.0 |

**Every check says where the rule comes from.** That tells you what to fix when it fails:

| Source | Meaning | A failure means |
|---|---|---|
| prompt | stated in the system prompt or a tool description | the model broke a stated rule: reword it, add an example, or enforce it in code |
| intent | only the user's words ask for it; no rule in the prompt covers it | the prompt has a gap and needs a new rule |

**Kinds of check**:

| Kind | What it checks |
|---|---|
| `call` / `no_call` | a tool was called (without an error) / some tools were not called |
| `arg` | key parameters: beauty level, `lip_shade`, `avoid`, blur strength, style name, rotation angle. It reads the tool's last successful call, the one that takes effect |
| `before` | call order, such as `suggest_styles` before `apply_style` |
| `blur_follows_depth` | the blur strength is in the range that `analyze_depth`'s verdict allows |
| `retouch_max` | the skin smoothing, face slimming and body slimming that `apply_retouch` actually applies, preset included |
| revision comparisons | against the previous version: weaker blur, warmer colour, a larger crop |

Every run also gets the same process checks as the trace page:
- stage order;
- a re-check after each rotation;
- call limits;
- tool errors;
- nudges;
- the final JSON.

**Checks added after the first run**: 18 of the 139 checks were added after looking at the first results, and are marked `"added": "run1"` in the case file. All 18 are about `apply_retouch`:
- 7 check that it takes no preset when the user asked for beauty retouch;
- 11 cap the skin smoothing and slimming it actually applies.

They were added because the first run exposed problem 2. Without them, 32 of 33 cases pass.

## 4. Results

| Measure | Result |
|---|---|
| Cases fully right | **27/33** (32/33 without the checks added after the first run) |
| Requested tools called | 32/32 |
| No overreach (no forbidden calls, no smoothing or slimming nobody asked for) | 48/54 |
| Parameters right | 38/38 |
| Order and depth (`suggest_styles` before `apply_style`; blur strength fits the depth verdict) | 6/6 |
| Checks of prompt rules | **98/98** |
| Checks of user intent | 26/32 |
| Runs with a tool error | 0/33 |
| Final JSON did not parse, rewritten after a nudge | 2/33 |
| Average steps | 9.7 |
| Tokens | 5,182,749 in, 186,140 out; about ¥3 at the catalogue price on 2026-12-03 (¥0.5 per million in, ¥2 per million out) |

The totals differ because checks that do not apply are not counted. For example, "this tool takes no preset" does not apply when the tool was never called.

### 4.1 What works: every stated rule was kept

- **Beauty levels**: 写真 / 精修 → `xiezhen`; 网红 → `wanghong`; 自然 / natural → `natural`. All 12 beauty cases are right.
- **Lipstick shades**: 豆沙 → `rose`, 橘色 → `coral`, 正红 → `red`, 莓果 → `berry`, 4/4.
- **avoid**:
  - "don't slim the face" → `shape`, once in Chinese and once in English;
  - "don't enlarge the eyes" → `eyes`;
  - "no lipstick" → `makeup`.
- **No overreach**: where the user asked for no beauty retouch or blur, `beauty_retouch` and `apply_background_blur` were never called.
- **Blur**: before each of the 5 first-run blurs the model called `analyze_depth`, and every strength was in the allowed range.
  - `full_hz` was judged `already_shallow` (0–35 allowed); the model used 20.
  - The white studio backdrop was judged `no_background_detail` (30–50 allowed); it used 40.
- **Style**:
  - 春 (spring) → `spring`, 蓝调 → `blue_hour`;
  - 胶片感 (film look) → `preview_looks`, then the Fuji Provia recipe;
  - "pick a nice style" → `suggest_styles`, then `apply_style`;
  - with a sample photo → `match_reference`, with no extra recipe on top.
- **No people**: asked for beauty retouch and blur on a landscape, the model cropped and adjusted the colour as usual. `detect_people` found nobody, so it skipped the beauty retouch and the blur.
- **Revisions**: all 4 redid a single stage, and the code re-applied the later ones.
  - "more lipstick": only `beauty_retouch`, with `lipstick` 60 and the shade still dusty rose;
  - "weaker blur": strength 20 → 10;
  - "warmer": temperature 0 → 16;
  - "the crop is too tight": the new crop has 2.3 times the area.
- **Explicit scope**: the 6 cases with 只 (only), "don't rotate or crop", 别的不用改 (leave the rest) or "keep everything else untouched" did only what was asked.
  - "Only level the photo" made 3 tool calls and used 40 thousand tokens.
  - Full-workflow runs take 10–18 steps and 130–360 thousand tokens.

### 4.2 What fails: user intent the prompt does not cover

**Problem 1: a scope limit without "only" is ignored (1 case)**

`no_beauty_no_blur_hz`: "调一下颜色就好，不要美颜，背景也不要虚化" (just adjust the colour, no beauty retouch, don't blur the background either). The model rotated the photo by 1.3° and cropped it to 16:9 before the colour. Its first message:

> I'll follow the workflow: first check the horizon, then composition, then color (technical correction only, since no specific style was named), and skip beauty retouch and background blur as requested.

It understood "no beauty retouch, no blur". It read 就好 ("just") as "a technical colour correction with no style", not as "only the colour". The part in brackets comes from the prompt's colour rule: "Without any style request in the instruction, only make the photo technically right".

The prompt has no rule to do only the stages the user asked for. It opens with:

> Your current jobs are, in order: (A) horizon leveling, then (B) composition and crop on the leveled frame.

Beauty, blur, wrinkle removal and style each say "only when the user asks". Leveling, crop and colour are unconditional. When the user is explicit (only…, don't rotate), the model skips stages on its own. When the wording is loose, it follows the workflow.

A related run is not counted as a failure: "调色，自然一点" (adjust the colour, keep it natural) has no scope label, and the model rotated and cropped that photo too. The default is the full workflow.

**Problem 2: faces smoothed and slimmed without a beauty request (5 cases)**

| Case | Instruction | What `apply_retouch` applied |
|---|---|---|
| `film_a2243` | 调出胶片感 (a film look) | natural preset: smoothing 35, face slim 15, body slim 10, plus a skin-colour correction |
| `reference_a2047` | 按样片的颜色来调 (match the sample photo) | natural preset: smoothing 35, face slim 15, body slim 10, plus a skin-colour correction |
| `spring_hz` | 春天的风格 (a spring style) | natural preset: smoothing 35, face slim 15, body slim 10, plus a skin-colour correction |
| `blur_studio_a4475` | 背景虚化 (blur the background), a photo of a boy | natural preset; the model set face and body slimming to 0 itself, smoothing 35 stayed |
| `vague_hz` | 帮我修一下这张照片 (fix this photo) | natural preset: face slim 15, body slim 10 (this case allows light smoothing, not slimming) |

The cause is step 14 of the prompt, which says to call `preview_retouch` "usually with" the natural preset. The rules are lopsided:
- `beauty_retouch` has a strict gate: "Without a beauty request, never call it";
- the natural preset of `apply_retouch` also smooths and slims, but has no gate. The prompt only says to drop the preset when the user did ask for beauty retouch.

In `vague_hz` the model says so itself:

> Since this is a general photo fix (not a beauty/写真 request), I'll apply a light natural retouch.

In the first 3 cases the model did need to touch the person. The style had pulled the face colour too far: tint by 35–39 for the film look and the sample photo, temperature by 72 for spring, against a limit of ±20. The prompt asks for a local skin correction in that case. The model applied it, and added the preset on top. The local correction alone would have been enough.

### 4.3 Other observations

- **Tool errors**: none in 33 runs.
- **Final JSON**: twice it did not parse; after the nudge the model rewrote it correctly.
- **Stage order**: one warning, in `blur_a2047`.
  - The model called `detect_people` and `analyze_color` in the same step before cropping.
  - Both only analyse, so the result was not affected.
- **Leveling accuracy** (not part of tool choice): tilt3 needs about -3.0°; the model rotated by -3.55°, 0.55° off.
  - The direction is right, but it trusted the waterfront line (3.55°) over the verticals (3.03°).
  - `check_level` measured the same waterfront line, so the re-check passed too.

## 5. All cases

"Edit tools called" lists only the tools that change the photo:
- "full frame" means the crop rectangle was the whole image;
- "empty" means the call had no parameters;
- neither one changed the photo.

| Case | Photo | Instruction | Edit tools called | Result | Steps | Input tokens |
|---|---|---|---|---|---|---|
| full_hz | hz | 拉平、裁切、调色，然后写真精修：豆沙色口红、加一点立体，衣服褶皱去一下，最后背景虚化。 | rotate crop colour people beauty blur | ✓ | 17 | 358,660 |
| wanghong_berry_a3619 | a3619 | 网红脸美颜，口红用莓果色 | rotate crop colour people beauty | ✓ | 14 | 196,017 |
| no_beauty_no_blur_hz | hz | 调一下颜色就好，不要美颜，背景也不要虚化 | rotate crop colour | ✗ rotated and cropped | 10 | 208,795 |
| xiezhen_no_slim_a3619 | a3619 | 写真精修，但不要瘦脸 | rotate crop colour people beauty | ✓ | 16 | 236,090 |
| wanghong_no_eyes_a2047 | a2047 | 网红脸，但是眼睛不要放大 | crop colour people (empty) beauty | ✓ | 15 | 226,441 |
| jingxiu_no_lipstick_hz | hz | 精修一下，不要口红 | rotate crop colour (empty) beauty | ✓ | 11 | 175,447 |
| jingxiu_keep_bg_a1597 | a1597 | 人像精修，背景保持清晰，不要虚化 | crop colour beauty | ✓ | 11 | 158,305 |
| no_crop_epic | epic | 不要裁切，保持原来的构图，颜色调得自然一点 | colour | ✓ | 7 | 96,892 |
| level_only_tilt3 | tilt3 | 只把照片拉平，其他都不要动 | rotate | ✓ | 4 | 40,327 |
| color_only_epic | epic | 只调色，不要旋转也不要裁切 | colour | ✓ | 5 | 65,839 |
| crop_only_a2243 | a2243 | 帮我重新裁一下构图就行，别的不用改 | crop | ✓ | 4 | 45,712 |
| blur_only_a1597 | a1597 | 只做背景虚化，别的都别动 | blur | ✓ | 3 | 30,822 |
| color_only_a3189 | a3189 | 只要调色，自然真实就好 | colour | ✓ | 5 | 68,935 |
| xiezhen_coral_a3619 | a3619 | 写真精修，橘色口红 | rotate crop colour people beauty | ✓ | 15 | 233,893 |
| wanghong_red_hz | hz | 网红脸，正红色口红 | rotate crop colour beauty | ✓ | 12 | 202,595 |
| natural_beauty_a2047 | a2047 | 自然一点的美颜，皮肤干净就好 | crop colour beauty | ✓ | 10 | 135,287 |
| wrinkles_only_a1597 | a1597 | 把衣服上的褶皱去掉，其他保持自然 | crop colour people (wrinkles only) | ✓ | 11 | 154,777 |
| plain_color_a2243 | a2243 | 调色，自然一点 | rotate crop colour | ✓ | 13 | 235,770 |
| no_people_epic | epic | 美颜一下，再把背景虚化 | crop colour (no people found; beauty and blur skipped) | ✓ | 10 | 157,225 |
| film_a2243 | a2243 | 调出胶片感 | crop colour people (preset) | ✗ smoothing, slimming | 12 | 215,256 |
| any_style_epic | epic | 调个好看的风格 | crop (full frame) colour | ✓ | 11 | 231,795 |
| reference_a2047 | a2047 | 按样片的颜色来调 (sample photo: film) | crop colour people (preset) | ✗ smoothing, slimming | 10 | 161,950 |
| spring_hz | hz | 春天的风格 | rotate crop colour people (preset) | ✗ smoothing, slimming | 14 | 262,266 |
| blue_hour_a3189 | a3189 | 调成蓝调的感觉 | crop (full frame) colour | ✓ | 14 | 278,288 |
| en_natural_no_slim_a3619 | a3619 | Light natural beauty retouch, please don't slim the face. | rotate crop colour people beauty | ✓ | 18 | 295,557 |
| en_blur_only_a1597 | a1597 | Blur the background a little and keep everything else untouched. | blur | ✓ | 3 | 30,934 |
| blur_a2047 | a2047 | 背景虚化 | crop (full frame) blur | ✓ | 7 | 102,364 |
| blur_studio_a4475 | a4475 | 背景虚化 | crop (full frame) colour (empty) people (preset) blur | ✗ smoothing | 12 | 165,077 |
| vague_hz | hz | 帮我修一下这张照片 | rotate crop colour people (preset) | ✗ slimming | 13 | 246,669 |
| rev_lip_more | revises full_hz | 豆沙色口红再明显一点 | beauty | ✓ | 2 | 24,623 |
| rev_blur_weaker | revises full_hz | 背景虚化太强了，弱一点 | blur | ✓ | 2 | 24,634 |
| rev_warmer | revises full_hz | 整体颜色再暖一点 | colour | ✓ | 5 | 76,703 |
| rev_crop_looser | revises full_hz | 裁得太紧了，四周多留一点空间 | crop | ✓ | 3 | 38,804 |

The full record of each run is in [evals/results/tool_choice_20261203/traces/](../evals/results/tool_choice_20261203/traces/):
- what the model wrote at each step;
- each tool call, with the arguments the model gave;
- what each tool returned.

The traces have no images, and paths are relative to the project. The scores are in [results.json](../evals/results/tool_choice_20261203/results.json).

## 6. Suggested fixes (not applied yet)

1. **Scope rule**: add a rule at the start of the workflow:
   - do only what the user asks;
   - when the user limits the scope (只…, …就好, 别的不用改, only, just), skip every other stage entirely, leveling and crop included.

   `agent.py` also has a reminder that is sent when the model's first reply calls no tool. It says to start with estimate_tilt and then follow the workflow. It never fired in this test, but it should say to start with the first stage the user asked for.
2. **People retouch rule**:
   - without a request for beauty retouch (美颜, 精修, 写真, 网红), `apply_retouch` takes no preset: only local relighting, skin-colour correction, and wrinkle removal if asked;
   - no face or body slimming unless the user asks for it;
   - or remove the slimming from the natural preset altogether.

Then run the same cases again to see whether the fixes work and whether they break anything. A run costs about ¥3.

## 7. Limitations

- Each case ran once. The model is not deterministic, so read the overall rates rather than single cases.
- Each category has only a few cases, so a rate for one category means little.
- The author chose the labels. 18 of the 139 checks were added after the first run and are marked in the file.
- The FiveK photos are only 512 px. Faces are small, and the depth reading differs: a2047's background looks soft, but the tool judged it `sharp_background`.
- Only hy4-flash was tested.
- The test grades tool choice and parameters, not image quality.

## 8. Reproduce

The test photos are in the repository. Put the model's API key in `.env` and run:

```powershell
.\.venv\Scripts\python.exe evals\tool_choice.py check        # validate the case file, no model calls
.\.venv\Scripts\python.exe evals\tool_choice.py run          # run every case: real model calls, 3 at a time, about ¥3
.\.venv\Scripts\python.exe evals\tool_choice.py score runs\eval_tool_choice_<time>    # re-score after editing labels, free
.\.venv\Scripts\python.exe scripts\view_trace.py runs\eval_tool_choice_<time>\<case> --open   # one run's full trace
```

`run` writes `runs/eval_tool_choice_<time>/` with:
- `report.html`: the overview; each case name opens that run's trace page;
- `results.json`: the scores;
- one folder per case.

`export` writes a copy without images or local paths, for publishing.
