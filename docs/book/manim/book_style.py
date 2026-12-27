"""Shared visual style and helpers for the book's static Manim figures.

Plain labels use Manim's native Text/MarkupText. Labels with mathematics use
TL() / TX(), which typeset real LaTeX with LuaLaTeX and pdftocairo (Noto Sans
text, Latin Modern math; no dvisvgm needed). Chapter scripts add the parent directory to sys.path and import
this module.
"""

from __future__ import annotations

import os

import numpy as np
from manim import *

BG = "#FFFFFF"
INK = "#0F172A"
MUTED = "#475569"
AXIS = "#64748B"
GRID = "#CBD5E1"
PANEL = "#F8FAFC"
PANEL_STROKE = "#E2E8F0"

BLUE = "#2563EB"
ORANGE = "#EA580C"
PURPLE = "#7C3AED"
TEAL = "#0D9488"
ROSE = "#E11D48"
AMBER = "#B45309"
AMBER_HL = "#D97706"
AMBER_BG = "#FFF7ED"
AMBER_STROKE = "#FDBA74"
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
GREEN_STROKE = "#86EFAC"

FONT = "Noto Sans"


# Smallest font size T and M produce. 0 (no floor) except while a Storyboard
# scene is being built, where small labels would be unreadable in print.
FONT_FLOOR = BASE_FONT_FLOOR = int(os.environ.get("BOOK_FONT_FLOOR", "16"))


class font_scale:
    """Build content that will be scaled by `k` afterwards: inside the block the font floor is
    BASE_FONT_FLOOR / k, so labels end up at the floor size after the scaling.

        with font_scale(1.4):
            g = build_schematic()
        g.scale(1.4)
    """

    def __init__(self, k):
        self.k = k

    def __enter__(self):
        global FONT_FLOOR
        self._old = FONT_FLOOR
        FONT_FLOOR = BASE_FONT_FLOOR / self.k
        return self

    def __exit__(self, *exc):
        global FONT_FLOOR
        FONT_FLOOR = self._old
        return False


# Labels that contain mathematics (sub/superscripts, Greek letters, operators,
# accented symbols) are typeset by LaTeX through TL(); see tex_labels.py. Set
# TOPO_OPT_PLAIN_LABELS=1 to fall back to Pango for every label.
import os as _os

_LATEX_LABELS = _os.environ.get("TOPO_OPT_PLAIN_LABELS", "0") != "1"


def _latex_label(markup, size, color, weight, is_markup, kwargs):
    if not _LATEX_LABELS or kwargs:
        return None
    from tex_labels import needs_math, to_latex

    if not needs_math(markup):
        return None
    try:
        lines = [TL(to_latex(line, is_markup), size, color, weight) for line in markup.split("\n")]
    except Exception as err:  # never fail a render on one label
        print(f"[book_style] LaTeX label failed, using Pango: {markup!r}: {err}".splitlines()[0])
        return None
    return lines[0] if len(lines) == 1 else VGroup(*lines).arrange(DOWN, buff=0.12 * size / 22, aligned_edge=LEFT)


def T(text, size=22, color=INK, weight=NORMAL, **kwargs):
    if "$" in text and not kwargs:
        return TL(text, size, color, weight)
    m = _latex_label(text, max(size, FONT_FLOOR), color, weight, False, kwargs)
    if m is not None:
        return m
    if "\n" in text and "line_spacing" not in kwargs:
        kwargs["line_spacing"] = 1.0   # Pango's default packs the lines too tightly
    return Text(text, font=FONT, font_size=max(size, FONT_FLOOR), color=color, weight=weight, **kwargs)


def M(markup, size=22, color=INK, weight=NORMAL, **kwargs):
    if "$" in markup and not kwargs:
        return TL(markup, size, color, weight)
    m = _latex_label(markup, max(size, FONT_FLOOR), color, weight, True, kwargs)
    if m is not None:
        return m
    if "\n" in markup and "line_spacing" not in kwargs:
        kwargs["line_spacing"] = 1.0
    return MarkupText(markup, font=FONT, font_size=max(size, FONT_FLOOR), color=color, weight=weight, **kwargs)


_TEX_PREAMBLE = r"""\documentclass[12pt]{article}
\usepackage{amsmath}
\usepackage{fontspec}
\usepackage{xcolor}
\usepackage{unicode-math}
\setmainfont{Noto Sans}[BoldFont={Noto Sans},BoldFeatures={RawFeature={axis={wght=700}}}]
\setmathfont{Latin Modern Math}[Scale=1.12]
\usepackage[active,tightpage]{preview}
\begin{document}\begin{preview}\mbox{%s}\end{preview}\end{document}
"""
_TEX_SCALE = {}


def _tex_svg(body):
    """Typeset `body` with LuaLaTeX (Noto Sans text, Latin Modern math) into an SVG, cached by content."""
    import hashlib
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    cache = Path(os.environ.get("TOPO_OPT_TEX_CACHE", Path(tempfile.gettempdir()) / "topopt-book-tex"))
    cache.mkdir(parents=True, exist_ok=True)
    # "rules2": stroked rules (fraction bars, radicals) are converted to fills, see _fill_rules
    key = hashlib.sha1(("rules2" + _TEX_PREAMBLE + body).encode()).hexdigest()[:16]
    svg = cache / f"{key}.svg"
    if not svg.exists():
        work = Path(tempfile.mkdtemp(dir=cache))
        (work / "t.tex").write_text(_TEX_PREAMBLE % body)
        r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=work,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"LaTeX failed for {body!r}:\n" + r.stdout[-1500:])
        raw = work / "raw.svg"
        subprocess.run(["pdftocairo", "-svg", "t.pdf", str(raw)], cwd=work, check=True)
        svg.write_text(_fill_rules(raw.read_text()))
    return svg


def _fill_rules(text):
    """pdftocairo draws TeX rules (fraction bars, radical overbars) as stroked line segments.
    Labels are drawn fill-only (TL sets stroke width 0), so turn each stroked segment
    "M x0 y0 L x1 y1" into a filled quadrilateral of the same thickness and transform."""
    import re

    def repl(m):
        tag = m.group(0)
        if 'fill="none"' not in tag or "stroke-width" not in tag:
            return tag
        d = re.search(r'd="\s*M\s*([-\d.e]+)\s+([-\d.e]+)\s+L\s*([-\d.e]+)\s+([-\d.e]+)\s*"', tag)
        w = re.search(r'stroke-width="([-\d.e]+)"', tag)
        if not d or not w:
            return tag
        x0, y0, x1, y1 = map(float, d.groups())
        hw = float(w.group(1)) / 2
        L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1.0
        nx, ny = -(y1 - y0) / L * hw, (x1 - x0) / L * hw
        pts = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
        dd = "M " + " L ".join(f"{a:.6f} {b:.6f}" for a, b in pts) + " Z"
        col = re.search(r'stroke="([^"]+)"', tag)
        tr = re.search(r'transform="([^"]+)"', tag)
        return (f'<path fill="{col.group(1) if col else "rgb(0%, 0%, 0%)"}" fill-opacity="1" d="{dd}"'
                + (f' transform="{tr.group(1)}"' if tr else "") + "/>")

    return re.sub(r"<path\b[^>]*/>", repl, text)


def TL(label, size=22, color=INK, weight=NORMAL):
    r"""A label typeset by LaTeX: text in Noto Sans, math between $...$ in Latin Modern Math.

    Scaled so that its text matches T() of the same size. Use it for every label that
    contains mathematics, e.g. TL(r"$\Gamma_D$: $u=\bar u$").
    """
    size = max(size, FONT_FLOOR)
    body = rf"\textbf{{{label}}}" if weight == BOLD else label
    mob = SVGMobject(str(_tex_svg(body)), height=None, stroke_width=0, fill_opacity=1)
    if size not in _TEX_SCALE:  # match the height of a capital M in both systems
        ref = SVGMobject(str(_tex_svg("M")), height=None, stroke_width=0)
        _TEX_SCALE[size] = Text("M", font=FONT, font_size=size).height / ref.height
    mob.scale(_TEX_SCALE[size])
    mob.set_fill(color, opacity=1).set_stroke(width=0)
    if "textcolor" in body:  # keep per-span colours from the SVG
        mob = SVGMobject(str(_tex_svg(body)), height=None, stroke_width=0, fill_opacity=1).scale(_TEX_SCALE[size])
        for sub in mob.family_members_with_points():
            if sub.get_fill_color().to_hex().upper() in ("#000000",):
                sub.set_fill(color, opacity=1)
    mob._book_label, mob._book_text = True, label
    return mob


def TX(tex, size=22, color=INK):
    """Pure LaTeX math (without the $...$)."""
    return TL(f"${tex}$", size, color)


def header(title, subtitle=None):
    title_m = T(title, 34, INK, BOLD).move_to([0, 3.48, 0])
    # keep long titles and subtitles inside the frame instead of clipping at the edges
    if title_m.width > 13.6:
        title_m.scale_to_fit_width(13.6)
    if subtitle is None:
        return VGroup(title_m)
    sub_m = M(subtitle, 20, MUTED) if isinstance(subtitle, str) else subtitle
    if sub_m.width > 13.6:
        sub_m.scale_to_fit_width(13.6)
    sub_m.move_to([0, 2.92, 0])
    return VGroup(title_m, sub_m)


def density_color(rho):
    return interpolate_color(ManimColor("#F8FAFC"), ManimColor("#1E293B"), float(np.clip(rho, 0, 1)))


def soft_blue_color(rho):
    return interpolate_color(ManimColor("#EFF6FF"), ManimColor("#1D4ED8"), float(np.clip(rho, 0, 1)))


def rounded_panel(center, width, height, fill=PANEL, stroke=PANEL_STROKE, radius=0.18):
    rect = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=radius,
        fill_color=fill,
        fill_opacity=1,
        stroke_color=stroke,
        stroke_width=1.5,
    )
    rect.move_to([center[0], center[1], 0])
    return rect


def make_plot_axes(
    origin,
    width,
    height,
    xlim,
    ylim,
    xticks,
    yticks,
    xtick_labels=None,
    ytick_labels=None,
    x_label=None,
    y_label=None,
    tick_font=15,
    label_font=19,
    x_label_buff=0.55,
    y_label_buff=0.82,
    tick_len=0.06,
):
    """Draw a minimal 2-D axis frame with native Text tick labels.

    Returns (c2p, group), where c2p(x, y) maps data coordinates to scene points.
    """
    ox, oy = origin
    xmin, xmax = xlim
    ymin, ymax = ylim
    g = VGroup()
    g.add(
        Line([ox, oy, 0], [ox + width, oy, 0], color=AXIS, stroke_width=2.2),
        Line([ox, oy, 0], [ox, oy + height, 0], color=AXIS, stroke_width=2.2),
    )

    def c2p(x, y):
        return np.array(
            [
                ox + (x - xmin) / (xmax - xmin) * width,
                oy + (y - ymin) / (ymax - ymin) * height,
                0.0,
            ]
        )

    if xtick_labels is None:
        xtick_labels = [f"{v:g}" for v in xticks]
    if ytick_labels is None:
        ytick_labels = [f"{v:g}" for v in yticks]

    xt, yt = [], []
    for x, lab in zip(xticks, xtick_labels):
        px, py, _ = c2p(x, ymin)
        tick = Line([px, py, 0], [px, py - tick_len, 0], color=AXIS, stroke_width=1.8)
        g.add(tick)
        if lab is not None:
            txt = T(lab, tick_font, MUTED)
            txt.next_to(tick, DOWN, buff=0.07)
            g.add(txt)
            xt.append(txt)

    for y, lab in zip(yticks, ytick_labels):
        px, py, _ = c2p(xmin, y)
        tick = Line([px, py, 0], [px - tick_len, py, 0], color=AXIS, stroke_width=1.8)
        g.add(tick)
        if lab is not None:
            txt = T(lab, tick_font, MUTED)
            txt.next_to(tick, LEFT, buff=0.07)
            g.add(txt)
            yt.append(txt)

    # axis labels sit at the requested offset, but never on top of the tick labels
    if x_label is not None:
        xl = M(x_label, label_font, INK).move_to([ox + width / 2, oy - x_label_buff, 0])
        if xt:
            floor = min(m.get_bottom()[1] for m in xt) - 0.06
            if xl.get_top()[1] > floor:
                if os.environ.get("BOOK_AXIS_LOG"):
                    print(f"[axismove] x {x_label!r} by {xl.get_top()[1] - floor:.2f}")
                xl.shift((floor - xl.get_top()[1]) * UP)
        g.add(xl)
    if y_label is not None:
        yl = M(y_label, label_font, INK).rotate(PI / 2).move_to([ox - y_label_buff, oy + height / 2, 0])
        if yt:
            wall = min(m.get_left()[0] for m in yt) - 0.06
            if yl.get_right()[0] > wall:
                if os.environ.get("BOOK_AXIS_LOG"):
                    print(f"[axismove] y {y_label!r} by {yl.get_right()[0] - wall:.2f}")
                yl.shift((wall - yl.get_right()[0]) * RIGHT)
        g.add(yl)

    return c2p, g


def plot_curve(c2p, func, xlim, color, stroke_width=4.2, dashed=False, num_dashes=20):
    curve = ParametricFunction(
        lambda x: c2p(x, func(x)),
        t_range=list(xlim),
        color=color,
        stroke_width=stroke_width,
    )
    if dashed:
        return DashedVMobject(curve, num_dashes=num_dashes, dashed_ratio=0.55, color=color)
    return curve


def legend_line(color, dashed=False, width=0.42):
    if dashed:
        return DashedLine(
            [-width / 2, 0, 0], [width / 2, 0, 0], color=color, stroke_width=2.6, dash_length=0.065, dashed_ratio=0.55
        )
    return Line([-width / 2, 0, 0], [width / 2, 0, 0], color=color, stroke_width=3.6)


def legend_row(label, color, dashed=False, font_size=17, sample_width=0.42):
    text_m = label if isinstance(label, Mobject) else M(label, font_size, INK)
    return VGroup(legend_line(color, dashed, sample_width), text_m).arrange(RIGHT, buff=0.18)


def legend_block(rows, center, buff=0.12):
    group = VGroup(*rows).arrange(DOWN, aligned_edge=LEFT, buff=buff)
    group.move_to([center[0], center[1], 0])
    return group


def dashed_segment(c2p, x1, y1, x2, y2, color=MUTED):
    return DashedLine(
        c2p(x1, y1),
        c2p(x2, y2),
        color=color,
        stroke_width=2.0,
        dash_length=0.065,
        dashed_ratio=0.55,
    )


def cell_squares(
    field,
    center,
    cell_size,
    spacing,
    color_func=density_color,
    stroke_color=GRID,
    stroke_width=1.1,
    corner_radius=0.0,
):
    """Draw a rows x cols array of colored cells centered at `center`."""
    arr = np.asarray(field, dtype=float)
    rows, cols = arr.shape
    cx, cy = center
    out = VGroup()
    for r in range(rows):
        for c in range(cols):
            if corner_radius > 0:
                cell = RoundedRectangle(
                    width=cell_size,
                    height=cell_size,
                    corner_radius=corner_radius,
                    fill_color=color_func(arr[r, c]),
                    fill_opacity=1,
                    stroke_color=stroke_color,
                    stroke_width=stroke_width,
                )
            else:
                cell = Square(
                    side_length=cell_size,
                    fill_color=color_func(arr[r, c]),
                    fill_opacity=1,
                    stroke_color=stroke_color,
                    stroke_width=stroke_width,
                )
            cell.move_to([cx + (c - (cols - 1) / 2) * spacing, cy + ((rows - 1) / 2 - r) * spacing, 0])
            out.add(cell)
    return out


def arrow(start, end, color=MUTED, stroke_width=4, tip_length=0.16):
    return Arrow(
        start,
        end,
        buff=0,
        color=color,
        stroke_width=stroke_width,
        tip_length=tip_length,
        max_tip_length_to_length_ratio=0.35,
    )


def on_bg(m, color=BG, opacity=0.92, buff=0.04):
    """A label on a background patch, so grid lines and curves do not run through its text."""
    return VGroup(BackgroundRectangle(m, color=color, fill_opacity=opacity, buff=buff), m)


def _first_text(m):
    for sub in m.get_family():
        if isinstance(sub, (Text, MarkupText)):
            return sub.original_text[:40]
    return ""


class Storyboard(Scene):
    """Lay a slide-style scene out as one static diagram.

    A slide-style ``construct`` fades in a header and then a sequence of acts
    in the same place. Subclass the animated scene together with this class
    (``class XStatic(Storyboard, X)``) and render it with ``-s``: every
    top-level mobject that enters the scene is collected (a fade-out restores
    it afterwards, so each act keeps its final look), and the acts are then
    arranged on a grid under the header.

    story_cols    acts per row
    story_groups  lists of act indices that form one panel (default: one act each)
    story_drop    act indices to leave out (e.g. a closing summary)
    story_row_w   widest row before it is scaled down (the frame is ~14.2 wide)
    story_font_floor  smallest font size for T and M while the acts are built
    """

    story_cols = 2
    story_groups = None
    story_drop = ()
    story_gap = 0.45
    story_row_w = 16.0
    story_font_floor = 0
    story_cards = True

    def setup(self):
        global FONT_FLOOR
        super().setup()
        FONT_FLOOR = max(self.story_font_floor, BASE_FONT_FLOOR)
        self._story = []
        self._story_ids = set()

    def add(self, *mobjects):
        for m in mobjects:
            if id(m) not in self._story_ids:
                self._story_ids.add(id(m))
                self._story.append(m)
        return super().add(*mobjects)

    def wait(self, *args, **kwargs):
        return None

    def story_panels(self, acts):
        groups = self.story_groups or [[i] for i in range(len(acts)) if i not in self.story_drop]
        return [Group(*[acts[i] for i in g]) for g in groups]

    def tear_down(self):
        header_, *acts = self._story
        for i, a in enumerate(acts):
            print(f"[storyboard] act {i}: {type(a).__name__} w={a.width:.2f} h={a.height:.2f} '{_first_text(a)}'")
        self.clear()
        panels = self.story_panels(acts)
        gap, pad = self.story_gap, 0.35
        cols = self.story_cols
        rows = [panels[i : i + cols] for i in range(0, len(panels), cols)]
        for r in rows:  # a row wider than story_row_w shrinks as a whole
            w = sum(p.width + 2 * pad for p in r) + gap * (len(r) - 1)
            if w > self.story_row_w:
                for p in r:
                    p.scale((self.story_row_w - gap * (len(r) - 1) - 2 * pad * len(r)) / (w - gap * (len(r) - 1) - 2 * pad * len(r)))
        y = header_.get_bottom()[1] - 0.35
        cards = VGroup()
        for r in rows:
            h = max(p.height for p in r) + 2 * pad
            ws = [p.width + 2 * pad for p in r]
            x = -(sum(ws) + gap * (len(r) - 1)) / 2
            for p, w in zip(r, ws):
                p.move_to([x + w / 2, y - pad - p.height / 2, 0])  # top-aligned
                if self.story_cards:
                    cards.add(rounded_panel([x + w / 2, y - h / 2], w, h))
                x += w + gap
            y -= h + gap
        header_.move_to([0, header_.get_center()[1], 0])
        content = Group(header_, cards, *panels)
        w, h = content.width + 0.5, content.height + 0.5
        print(f"[storyboard] content {w:.2f} x {h:.2f}; matching -r 1600,{round(1600 * h / w)}")
        k = min(config.frame_width / w, config.frame_height / h)
        content.scale(k).move_to(ORIGIN)
        # Smallest line of text at the book's display width (~730 px for a full-width figure).
        px = sorted(
            m.height / (w * k) * 730
            for m in content.get_family()
            if isinstance(m, (Text, MarkupText)) and "\n" not in m.original_text and m.height > 0
        )
        if px:
            print(f"[storyboard] text height at 730 px: min {px[0]:.1f}, 10% {px[len(px) // 10]:.1f} px")
        super().add(cards, *panels, header_)
        super().tear_down()


class FinalFrame(Scene):
    """Render an animated scene's last frame as a static figure (with -s).

    For scenes whose final frame already shows every step. ``final_font_floor``
    raises small labels to a size that is readable at the book's figure width.
    """

    final_font_floor = 20

    def setup(self):
        global FONT_FLOOR
        super().setup()
        FONT_FLOOR = max(self.final_font_floor, BASE_FONT_FLOOR)

    def wait(self, *args, **kwargs):
        return None


# ---------------------------------------------------------------------------
# Flow diagrams (loops and pipelines that Mermaid can only lay out in one line)
# ---------------------------------------------------------------------------


def step_box(title, body=None, tag=None, color=BLUE, width=2.6, height=None, optional=False,
             title_size=22, body_size=18):
    """A rounded step box: bold title, optional muted body lines, optional chapter tag below.

    Titles and bodies take Pango markup (use <sub>, <sup>). `optional=True` draws a dashed outline.
    Returns a VGroup whose first element is the box outline (used for anchoring arrows).
    """
    title_g = VGroup(*[M(t, title_size, INK, BOLD) for t in title.split("\n")]).arrange(DOWN, buff=0.06)
    lines = VGroup(title_g)
    if body:
        for b in body.split("\n"):
            lines.add(M(b, body_size, MUTED))
    lines.arrange(DOWN, buff=0.1)
    if lines.width > width - 0.3:
        lines.scale_to_fit_width(width - 0.3)
    h = height or max(lines.height + 0.45, 1.0)
    box = RoundedRectangle(width=width, height=h, corner_radius=0.14, fill_color=PANEL, fill_opacity=1,
                           stroke_color=color, stroke_width=2.6)
    if optional:
        box = VGroup(RoundedRectangle(width=width, height=h, corner_radius=0.14, fill_color=PANEL,
                                      fill_opacity=1, stroke_width=0),
                     DashedVMobject(RoundedRectangle(width=width, height=h, corner_radius=0.14,
                                                     stroke_color=color, stroke_width=2.6), num_dashes=40))
    lines.move_to(box)
    g = VGroup(box, lines)
    if tag:
        g.add(M(tag, 16, AXIS).next_to(box, DOWN, buff=0.08))
    return g


def _edge_mid_label(a, b, label, size=17, color=MUTED, side=UP):
    t = M(label, size, color)
    t.next_to((a + b) / 2, side, buff=0.08)
    return on_bg(t, BG, opacity=1.0, buff=0.03)


def flow_arrow(a, b, color=AXIS, dashed=False, label=None, label_side=UP, label_color=MUTED, stroke_width=3.2):
    """A straight arrow from point a to point b, optionally dashed and labelled."""
    if dashed:
        line = DashedLine(a, b, color=color, stroke_width=stroke_width, dash_length=0.12)
        line.add_tip(tip_length=0.15, tip_width=0.15)
        g = VGroup(line)
    else:
        g = VGroup(arrow(a, b, color=color, stroke_width=stroke_width + 0.8, tip_length=0.15))
    if label:
        g.add(_edge_mid_label(np.array(a), np.array(b), label, color=label_color, side=label_side))
    return g


def elbow_arrow(points, color=AXIS, dashed=False, label=None, label_at=None, label_color=MUTED, stroke_width=3.2):
    """A polyline arrow through `points` (the last segment carries the tip)."""
    pts = [np.array(p, dtype=float) for p in points]
    g = VGroup()
    for p, q in zip(pts[:-2], pts[1:-1]):
        seg = DashedLine(p, q, color=color, stroke_width=stroke_width, dash_length=0.12) if dashed else \
            Line(p, q, color=color, stroke_width=stroke_width + 0.8)
        g.add(seg)
    g.add(flow_arrow(pts[-2], pts[-1], color=color, dashed=dashed, stroke_width=stroke_width))
    if label:
        i = label_at if label_at is not None else len(pts) // 2 - 1
        t = M(label, 17, label_color)
        mid = (pts[i] + pts[i + 1]) / 2
        horizontal = abs(pts[i][1] - pts[i + 1][1]) < 1e-6
        t.next_to(mid, DOWN if horizontal else LEFT, buff=0.1)
        g.add(on_bg(t, opacity=1.0, buff=0.03))
    return g


def snake_positions(n, cols, x_span=12.6, y_top=1.2, row_gap=2.2, reverse_odd=True):
    """Centers for n boxes in rows of `cols`; odd rows run right-to-left when reverse_odd."""
    dx = x_span / max(cols - 1, 1)
    out = []
    for k in range(n):
        r, c = divmod(k, cols)
        if reverse_odd and r % 2 == 1:
            c = cols - 1 - c
        out.append(np.array([-x_span / 2 + c * dx, y_top - r * row_gap, 0.0]))
    return out


# ---------------------------------------------------------------------------
# Layout check: after a scene is built, report labels that leave the frame or
# cross the border of the panel they sit in (e.g. after a font-size change).
# Reports go to stdout and, if BOOK_LAYOUT_REPORT is set, to that file.

def _label_leaves(mob):
    for m in mob.get_family():
        if isinstance(m, (Text, MarkupText)) or (isinstance(m, SVGMobject) and getattr(m, "_book_label", False)):
            yield m


def _layout_problems(scene, tol=0.02):
    fw, fh = config.frame_width / 2, config.frame_height / 2
    labels, boxes, seen = [], [], set()
    for top in scene.mobjects:
        for m in top.get_family():
            if id(m) in seen:
                continue
            seen.add(id(m))
            # any box drawn around content (panels, cards, plates, legend frames)
            if isinstance(m, Rectangle) and not isinstance(m, BackgroundRectangle) and m.width > 0.2 and m.height > 0.18 and \
                    (m.get_fill_opacity() > 0 or m.get_stroke_width() > 0):
                boxes.append(m)
        labels.extend(l for l in _label_leaves(top) if l.family_members_with_points())
    out = []
    for l in labels:
        if l.get_fill_opacity() < 0.05 and l.get_stroke_opacity() < 0.05:
            continue  # faded out
        x0, y0 = l.get_corner(DL)[:2]
        x1, y1 = l.get_corner(UR)[:2]
        name = getattr(l, "_book_text", None) or getattr(l, "text", "") or type(l).__name__
        if x0 < -fw + tol or x1 > fw - tol or y0 < -fh + tol or y1 > fh - tol:
            out.append(f"off-frame: {name[:70]!r}")
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best = None
        for b in boxes:
            bx0, by0 = b.get_corner(DL)[:2]
            bx1, by1 = b.get_corner(UR)[:2]
            if bx0 < cx < bx1 and by0 < cy < by1 and (bx1 - bx0) * (by1 - by0) > (x1 - x0) * (y1 - y0) * 0.9:
                if best is None or b.width * b.height < best.width * best.height:
                    best = b
        if best is not None:
            bx0, by0 = best.get_corner(DL)[:2]
            bx1, by1 = best.get_corner(UR)[:2]
            m = 0.05  # labels need this much room inside a box border
            over = max(bx0 + m - x0, x1 - (bx1 - m), by0 + m - y0, y1 - (by1 - m))
            if over > 0:
                out.append(f"crosses box by {over:.2f}: {name[:70]!r}")
    return out


# Animation check (BOOK_ANIM_CHECK=1): one play() should change one region of the
# frame. Changes in two places far apart cannot both be followed by a viewer.
def _leaf_state(scene):
    st = {}
    for top in scene.mobjects:
        for m in top.family_members_with_points():
            pts = m.points
            try:
                look = str(m.get_fill_color()) + str(m.get_fill_opacity()) + str(m.get_stroke_opacity())
            except Exception:
                look = str(getattr(m, "pixel_array", np.zeros(1)).sum()) if hasattr(m, "pixel_array") else ""
            st[id(m)] = (m, hash(pts.tobytes()) if len(pts) else 0, look,
                         m.get_corner(DL)[:2].copy(), m.get_corner(UR)[:2].copy())
    return st


def _report_distant_changes(scene, before, after, gap=3.0):
    boxes = []
    for k, (m, h, c, lo, hi) in after.items():
        old = before.get(k)
        if old is None or old[1] != h or old[2] != c:
            boxes.append([lo[0], lo[1], hi[0], hi[1]])
    for k, (m, h, c, lo, hi) in before.items():
        if k not in after:
            boxes.append([lo[0], lo[1], hi[0], hi[1]])
    fw, fh = config.frame_width, config.frame_height
    boxes = [b for b in boxes if (b[2] - b[0]) < 0.8 * fw or (b[3] - b[1]) < 0.8 * fh]
    # ignore invisible bookkeeping (ValueTrackers, empty groups): zero-size or off-frame boxes
    boxes = [b for b in boxes if (b[2] - b[0]) + (b[3] - b[1]) > 1e-3
             and b[2] > -fw / 2 and b[0] < fw / 2 and b[3] > -fh / 2 and b[1] < fh / 2]
    if not boxes:
        return
    # merge boxes closer than 1 unit into clusters
    clusters = []
    for b in boxes:
        b = list(b)
        merged = True
        while merged:
            merged = False
            for c in clusters:
                if b[0] - 1 < c[2] and c[0] - 1 < b[2] and b[1] - 1 < c[3] and c[1] - 1 < b[3]:
                    b = [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
                    clusters.remove(c)
                    merged = True
                    break
        clusters.append(b)
    if len(clusters) < 2:
        return
    def dist(p, q):
        dx = max(0, max(p[0], q[0]) - min(p[2], q[2]))
        dy = max(0, max(p[1], q[1]) - min(p[3], q[3]))
        return (dx * dx + dy * dy) ** 0.5
    far = max(dist(p, q) for i, p in enumerate(clusters) for q in clusters[i + 1:])
    if far > gap:
        n = scene.__dict__.setdefault("_book_play_no", 0)
        desc = "; ".join(f"({(c[0] + c[2]) / 2:.1f},{(c[1] + c[3]) / 2:.1f}) {c[2] - c[0]:.1f}x{c[3] - c[1]:.1f}" for c in clusters)
        line = f"[anim] {type(scene).__name__}: play #{n} changes {len(clusters)} regions up to {far:.1f} apart: {desc}"
        print(line)
        rep = os.environ.get("BOOK_LAYOUT_REPORT")
        if rep:
            with open(rep, "a") as fh:
                fh.write(line + "\n")


try:
    from manim.manager import Manager as _Manager

    if not getattr(_Manager, "_book_layout_patched", False):
        _orig_construct = _Manager.construct

        def _construct_with_check(self):
            _orig_construct(self)
            try:
                probs = _layout_problems(self.scene)
            except Exception as err:  # never fail a render on the check
                probs = [f"check failed: {err}"]
            if probs:
                lines = [f"[layout] {type(self.scene).__name__}: {p}" for p in probs]
                print("\n".join(lines))
                rep = os.environ.get("BOOK_LAYOUT_REPORT")
                if rep:
                    with open(rep, "a") as fh:
                        fh.write("\n".join(lines) + "\n")

        _Manager.construct = _construct_with_check
        _Manager._book_layout_patched = True

    # animations: check the scene after every play() as well (end states of each step)
    if not getattr(Scene, "_book_play_patched", False):
        _orig_play = Scene.play

        def _play_with_check(self, *a, **k):
            try:
                before = _leaf_state(self) if os.environ.get("BOOK_ANIM_CHECK") else None
            except Exception as err:
                print(f"[anim] check failed: {err}")
                before = None
            r = _orig_play(self, *a, **k)
            self.__dict__["_book_play_no"] = self.__dict__.get("_book_play_no", 0) + 1
            if before is not None:
                try:
                    _report_distant_changes(self, before, _leaf_state(self))
                except Exception as err:
                    print(f"[anim] check failed: {err}")
            try:
                probs = _layout_problems(self)
            except Exception:
                probs = []
            if probs:
                seen = self.__dict__.setdefault("_book_seen_probs", set())
                new = [p for p in probs if p not in seen]
                seen.update(new)
                if new:
                    lines = [f"[layout] {type(self).__name__}: {p} (during animation)" for p in new]
                    print("\n".join(lines))
                    rep = os.environ.get("BOOK_LAYOUT_REPORT")
                    if rep:
                        with open(rep, "a") as fh:
                            fh.write("\n".join(lines) + "\n")
            return r

        Scene.play = _play_with_check
        Scene._book_play_patched = True
except ImportError:
    pass
