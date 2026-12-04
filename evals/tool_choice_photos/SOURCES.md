# Photos for the tool-choice test set

Test inputs for `evals/tool_choice.py`; the cases are in `evals/tool_choice_cases.json` and the results in
`docs/tool_choice_eval_en.md` / `docs/tool_choice_eval_zh.md`.

## MIT-Adobe FiveK photos (non-commercial research use only)

From the [MIT-Adobe FiveK dataset](https://data.csail.mit.edu/graphics/fivek/): the original DNG of each
photo (not one of the experts' retouched versions), rendered by this project's raw loader at 512 px on
the long side. FiveK licenses each photo under one of two research licences, included here; both allow
copying, changing and redistributing the images for your own non-commercial research, and require the
copyright notice and licence text to go with every copy. These images are not covered by the MIT licence
of the code.

| File | FiveK file | What it shows | Licence |
|---|---|---|---|
| a1597.png | a1597-DSC_0274 | woman standing at a stone wall, trees behind (mixed depth) | [LicenseAdobeMIT.txt](LicenseAdobeMIT.txt) |
| a2047.png | a2047-IMG_5163 | woman with glasses, close portrait, background already soft (green) | [LicenseAdobeMIT.txt](LicenseAdobeMIT.txt) |
| a4475.png | a4475-_DGW7819 | boy on a plain white studio backdrop | [LicenseAdobeMIT.txt](LicenseAdobeMIT.txt) |
| a2243.png | a2243-Ja_Pe-92 | man reading in a library (environmental portrait) | [LicenseAdobe.txt](LicenseAdobe.txt) |
| a3189.png | a3189-jn_2007_05_03__166 | Venice skyline at dusk, no people, level (horizon 0.1°, verticals 0.03°) | [LicenseAdobe.txt](LicenseAdobe.txt) |
| a3619.png | a3619-MB_20041016_5 | woman with curly hair and glasses at the beach | [LicenseAdobe.txt](LicenseAdobe.txt) |
| tilt3_a3189.png | made from a3189 | a3189 rotated 3.0° counter-clockwise (OpenCV, cubic), then cropped to the largest inscribed rectangle: a known tilt, so the right correction is about -3° | [LicenseAdobe.txt](LicenseAdobe.txt) |

## Other test photos

Used from where they already are in the repository:
- `demo/Asian_young_woman.jpg` (case photo `hz`): "Asian young woman" by Lu Yu, CC BY 2.0, unchanged
  (see [NOTICE.md](../../NOTICE.md)).
- `samples/epic_landscape.jpg` (case photo `epic`): Basile Morin, CC BY-SA 4.0.
- `samples/film.jpg`: minka6, CC BY 2.0, the sample photo (样片) of the reference case. See
  [samples/SOURCES.md](../../samples/SOURCES.md) for both.

These are test photos: don't tune prompts or train models on them, or the test stops measuring anything.
