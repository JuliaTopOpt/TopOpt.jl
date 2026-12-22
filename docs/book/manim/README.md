# Static Manim figures for the theory book

Conventions for all book figures:

- **Keep static figures simple.** One clear idea per figure, at most two or
  three simple visual components, short labels. Do not cram multi-panel
  sequences, long formula boxes, paragraphs, or many small callouts into one
  static frame. Move explanation to the caption or chapter text.
- **Use a short controlled MP4 animation if a concept needs several frames
  or sequential steps.** Prefer an animation over cramming 3+ sequential
  stages/panels into one static figure. Reveal one clean step at a time, keep
  text large and sparse, and end with `self.wait(4.0)` so the loop pauses on
  the final frame before repeating. Render MP4 plus a poster PNG
  (`<name>_poster.png`, extracted from the final frame) as in
  `13-stochastic/render.sh`. Embed with Quarto's video shortcode inside a
  fenced figure div so it gets player controls:
  ```
  ::: {#fig-short-label}
  {{< video figures/<chapter-slug>/<name>.mp4 >}}

  **Caption (animation).** ... Use the player controls to pause or scrub; the
  loop holds the final frame before repeating.
  :::
  ```
  `docs/book/video-widget.html` adds loop/autoplay/poster from the matching
  `_poster.png` asset. Do not put raw `<video>` HTML inside a fenced div
  (Pandoc leaves the div unclosed).
- **Rendering animations:** `render_anim` in `13-stochastic/render.sh` copies
  the Manim MP4 into `figures/` and extracts the final-frame poster with
  `ffmpeg -sseof -0.5 ...`. Do not use WebP for new animations.
- **Captions stay short.** State what the reader is looking at and, for an
  animation, that controls are available and the final frame holds. Put
  derivations and dense notation in the chapter prose, not in the caption or
  inside the figure.
- **Source:** `docs/book/manim/<chapter-slug>/figures.py` plus an executable
  `render.sh` in the same directory.
- **Assets:** static PNGs or looping WebP animations under
  `docs/book/figures/<chapter-slug>/`, rendered at 1600×900 (WebP 1400×788).
- **Embedding:** add figures to `docs/book/<chapter-slug>.qmd` with
  `![caption](figures/<chapter-slug>/name.png){#fig-short-label}` or the WebP
  equivalent at the matching section. Captions must stand on their own and
  match the chapter notation.
- **Shared style:** add the parent directory of the chapter script to `sys.path`
  and import `book_style.py` (see `01-problem/figures.py`, `03-filters/figures.py`,
  `12-levelset/figures.py`, `02-material/figures.py`).
- **No LaTeX:** the local TeX tree lacks `standalone.cls`; use Manim native
  `Text`/`MarkupText` through `T()` / `M()` from `book_style.py`.
  - Use Pango markup in `M()`: `ρ<sub>e</sub>`, `ρ<sup>3</sup>`.
  - Escape literal `<` / `>` as `&lt;` / `&gt;` inside markup strings.
  - `MarkupText` and `Text` do not accept an `align` kwarg; center lines with
    `VGroup(...).arrange(DOWN)`.
  - `header(title, subtitle)` renders the title as plain `Text`; keep title
    strings free of markup. Escape markup only in the subtitle (rendered via `M`).
- **Layout checks:** render each scene, inspect the PNG, and fix overflow/overlaps.
  Titles must fit the 1600 px frame; callout text must fit its rounded panel.
- **Render command:**
  `/tmp/opencode/manim-venv/bin/manim -qm -r 1600,900 -s --media_dir ... -o Scene docs/book/manim/<slug>/figures.py Scene`
  (Manim 0.22.1). Set `PYTHONDONTWRITEBYTECODE=1`.
- **render.sh template:** use `01-problem/render.sh` as the model; `MANIM` defaults
  to `manim` and is overridden locally with
  `MANIM=/tmp/opencode/manim-venv/bin/manim`.
- **Scope discipline:** figures go only in assigned chapters. Do not edit
  `_book/`, `memory-bank/`, `book_style.py`, or other chapters. Do not run
  `quarto render` (the main session verifies the book after integration).
- **Content discipline:** aim for focused figures where a visual clarifies a
  concept; skip pure API/reference/implementation lists. Typically 2–3 figures
  per concept-heavy chapter and 1–2 for implementation/practice/verification
  chapters. Mark schematic or illustrative figures as such in captions.
- Remove `__pycache__` directories before finishing.
