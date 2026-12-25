"""Chapter dependency map for the preface (index.qmd).

Hand-arranged instead of an automatic graph layout, so that each part of the
book is one band and the arrows inside a band never cross. Prerequisites from
another band are written under the box ("+ ...") instead of drawn as long
arrows across the figure.

Spacing is computed, not typed in: chains use one gap, every band is sized
from its content (title row, boxes, "+ ..." notes) with fixed padding, and the
bands are stacked with one gap. Box labels are centred on a fixed text height
(cap height to descender), so labels with and without descenders line up.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

config.frame_width = 16.0
config.frame_height = 16.4

BOX_H = 0.62        # box height
PAD_X = 0.26        # text-to-border padding inside a box
GAP = 0.62          # gap between boxes in a chain (room for an arrow)
FORK_GAP = 1.0      # gap before/after a fork (diagonal arrows need more room)
TAG_SIZE = 13
TAG_BUFF = 0.07
BAND_W = 15.4
BAND_PAD_TOP = 0.14    # band border to title
TITLE_GAP = 0.2        # title to the top of the boxes
BAND_PAD_BOT = 0.2     # lowest box or note to the band border
BAND_GAP = 0.12        # between bands
INNER = BAND_W / 2 - 0.35  # half-width available for content

PARTS = {
    "fnd": ("#EFF6FF", BLUE),
    "den": (GREEN_BG, GREEN),
    "der": (AMBER_BG, AMBER),
    "lvl": ("#F5F3FF", PURPLE),
    "fmp": ("#F0FDFA", TEAL),
    "ext": ("#FFF1F2", ROSE),
    "prc": (PANEL, MUTED),
}


def label(text, size=17, color=INK, **kwargs):
    """Text centred on a fixed line box: a hidden 'Hg' strut sets the vertical extent."""
    full = T("Hg" + text, size, color, **kwargs)
    lab = VGroup(*full[2:])
    strut_center_y = full.get_center()[1]
    lab.shift(UP * (0 - strut_center_y))  # line box centred on y = 0
    lab.shift(RIGHT * (0 - lab.get_center()[0]))
    return lab


class Box(VGroup):
    def __init__(self, text, part, dashed=False, extra=None):
        fill, stroke = PARTS[part]
        lab = label(text)
        w = max(1.5, lab.width + 2 * PAD_X)
        rect = RoundedRectangle(width=w, height=BOX_H, corner_radius=0.1, fill_color=fill,
                                fill_opacity=1, stroke_color=stroke, stroke_width=2.2)
        if dashed:
            outline = DashedVMobject(
                RoundedRectangle(width=w, height=BOX_H, corner_radius=0.1, stroke_color=stroke,
                                 stroke_width=2.2), num_dashes=max(24, int(w * 9)), dashed_ratio=0.6)
            rect = VGroup(RoundedRectangle(width=w, height=BOX_H, corner_radius=0.1, fill_color=fill,
                                           fill_opacity=1, stroke_width=0), outline)
        super().__init__(rect, lab)
        self.box = rect
        self.w = w
        if extra:
            tag = label("+ " + extra, TAG_SIZE, stroke, slant=ITALIC)
            tag.next_to(rect, DOWN, buff=TAG_BUFF)
            self.add(tag)
        self.has_tag = bool(extra)

    def at(self, x, y):
        self.shift(np.array([x, y, 0]) - self.box.get_center())
        return self


def chain(boxes, y, x_center=0.0, gaps=None, x_left=None, x_right=None):
    """Place boxes left to right with fixed gaps; centre, left-align or right-align the row."""
    gaps = gaps or [GAP] * (len(boxes) - 1)
    total = sum(b.w for b in boxes) + sum(gaps)
    if x_left is not None:
        x = x_left
    elif x_right is not None:
        x = x_right - total
    else:
        x = x_center - total / 2
    for i, b in enumerate(boxes):
        b.at(x + b.w / 2, y)
        x += b.w + (gaps[i] if i < len(gaps) else 0)
    return boxes


def spread(boxes, y, left=-INNER, right=INNER):
    """Place boxes with equal gaps between them across [left, right]."""
    gap = (right - left - sum(b.w for b in boxes)) / (len(boxes) - 1)
    return chain(boxes, y, gaps=[gap] * (len(boxes) - 1), x_left=left)


def link(a, b):
    """Arrow from box a to box b: side to side if they are apart horizontally, else top to bottom."""
    ra, rb = a.box, b.box
    gap = max(rb.get_left()[0] - ra.get_right()[0], ra.get_left()[0] - rb.get_right()[0])
    if gap > 0.25:
        right = rb.get_center()[0] > ra.get_center()[0]
        start = ra.get_right() if right else ra.get_left()
        end = rb.get_left() if right else rb.get_right()
    else:
        down = rb.get_center()[1] < ra.get_center()[1]
        start = ra.get_bottom() if down else ra.get_top()
        end = rb.get_top() if down else rb.get_bottom()
    d = end - start
    n = d / np.linalg.norm(d)
    return Arrow(start + 0.08 * n, end - 0.08 * n, buff=0, color=MUTED, stroke_width=3, tip_length=0.15,
                 max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=20)


def fork_down(a, b):
    """Arrow from the bottom of a to the top of b (for one box fanning out to a row below)."""
    s, e = a.box.get_bottom(), b.box.get_top()
    d = e - s
    n = d / np.linalg.norm(d)
    return Arrow(s + 0.06 * n, e - 0.06 * n, buff=0, color=MUTED, stroke_width=3, tip_length=0.15,
                 max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=20)


def make_band(part, title, content, note=None):
    """Wrap `content` (laid out with its first row at y = 0) in a band sized to fit it."""
    fill, stroke = PARTS[part]
    t = label(title, 16, stroke, weight=BOLD)  # line box centred on y = 0
    line_h = T("Hg", 16, stroke, BOLD).height
    top = content.get_top()[1] if len(content) else 0
    title_y = top + TITLE_GAP + line_h / 2
    band_top = title_y + line_h / 2 + BAND_PAD_TOP
    band_bot = content.get_bottom()[1] - BAND_PAD_BOT
    rect = RoundedRectangle(width=BAND_W, height=band_top - band_bot, corner_radius=0.16, fill_color=fill,
                            fill_opacity=0.35, stroke_color=stroke, stroke_width=1.2, stroke_opacity=0.6)
    rect.move_to([0, (band_top + band_bot) / 2, 0])
    t.shift([-BAND_W / 2 + 0.22 - t.get_left()[0], title_y, 0])  # shift, not move_to: keep the line box
    g = VGroup(rect, t, content)
    if note:
        n = label(note, 13, stroke, slant=ITALIC)
        n.shift([BAND_W / 2 - 0.22 - n.get_right()[0], title_y, 0])
        g.add(n)
    return g


class ChapterDependencies(Scene):
    def construct(self):
        self.camera.background_color = BG
        R = BOX_H / 2 + 0.24  # half the vertical distance of a two-way fork

        # --- Foundations: FEA forks into two reference chapters ------------------
        math_ = Box("Mathematical Background", "fnd")
        fea = Box("Finite-Element Analysis", "fnd")
        sol = Box("Linear Solvers", "fnd", dashed=True)
        ver = Box("Physics Variants & Verification", "fnd", dashed=True)
        col = max(sol.w, ver.w)
        total = math_.w + GAP + fea.w + FORK_GAP + col
        x0 = -total / 2
        math_.at(x0 + math_.w / 2, 0)
        fea.at(x0 + math_.w + GAP + fea.w / 2, 0)
        xc = x0 + math_.w + GAP + fea.w + FORK_GAP + col / 2
        sol.at(xc, R)
        ver.at(xc, -R)
        fnd = make_band("fnd", "Foundations", VGroup(math_, fea, sol, ver, link(math_, fea), link(fea, sol),
                                                     link(fea, ver)))

        # --- Density-based --------------------------------------------------------
        prob, mat, fil = chain([Box("The Standard Problem", "den"), Box("From Density to Stiffness", "den"),
                                Box("Filters and Projections", "den")], 0)
        den = make_band("den", "Density-based topology optimization",
                        VGroup(prob, mat, fil, link(prob, mat), link(mat, fil)))

        # --- Derivatives and optimizers -----------------------------------------
        ad = Box("Automatic Differentiation", "der")
        sens0 = Box("Sensitivities", "der")
        g_der = 0.55  # a bit tighter: the row starts further right so AD fits under Sensitivities
        sens, opt, mma, ipopt, ipm = chain([
            sens0, Box("Optimality conditions", "der"), Box("Gradient, SQP, MMA", "der"),
            Box("Ipopt", "der"), Box("Native interior point", "der", dashed=True)], 0,
            gaps=[g_der] * 4, x_left=-INNER + (ad.w - sens0.w) / 2)
        y2 = -(BOX_H + 0.62)
        ad.at(sens.box.get_center()[0], y2)
        al = Box("Augmented Lagrangian & SDP", "der")
        prac = Box("Practical guide", "der", extra="Filters")
        tobs = Box("TOBS (binary)", "der", dashed=True)
        # Row 2 is its own chain under Sensitivities; MMA fans out to AL and the practical guide diagonally.
        chain([ad, al, prac, tobs], y2, gaps=[GAP, 1.0, GAP], x_left=ad.box.get_left()[0])
        der = make_band("der", "Derivatives and optimizers", VGroup(
            sens, opt, mma, ipopt, ipm, ad, al, prac, tobs,
            link(sens, opt), link(opt, mma), link(mma, ipopt), link(ipopt, ipm), link(sens, ad),
            fork_down(mma, al), fork_down(mma, prac), link(prac, tobs)))

        # --- Level set: a diamond; the two middle chapters are independent ------
        ls = Box("Foundations", "lvl", extra="Ipopt")
        lsb = Box("Boundary evolution", "lvl")
        lsc = Box("Nodal map", "lvl", extra="Automatic Differentiation")
        lsd = Box("Connections", "lvl")
        lse = Box("Implementation", "lvl")
        col = max(lsb.w, lsc.w)
        total = ls.w + FORK_GAP + col + FORK_GAP + lsd.w + GAP + lse.w
        x = -total / 2
        ls.at(x + ls.w / 2, 0)
        xc = x + ls.w + FORK_GAP + col / 2
        Rl = BOX_H / 2 + 0.3
        lsb.at(xc, Rl)
        lsc.at(xc, -Rl)
        chain([lsd, lse], 0, x_left=x + ls.w + FORK_GAP + col + FORK_GAP)
        lvl = make_band("lvl", "Level-set method", VGroup(
            ls, lsb, lsc, lsd, lse, link(ls, lsb), link(ls, lsc), link(lsb, lsd), link(lsc, lsd), link(lsd, lse)),
            note="optional; the extensions below do not need it")

        # --- Feature mapping -----------------------------------------------------
        fmf, fmm, fmc = chain([Box("Foundations & capsules", "fmp", extra="Automatic Differentiation"),
                               Box("Moving morphable components & voids", "fmp"),
                               Box("Comparison", "fmp", extra="Level-set foundations")], 0, gaps=[GAP, GAP])
        fmp = make_band("fmp", "Feature mapping", VGroup(fmf, fmm, fmc, link(fmf, fmm), link(fmm, fmc)),
                        note="optional; the extensions below do not need it")

        # --- Extensions (two rows) -----------------------------------------------
        g1 = 0.5  # a slightly shorter arrow gap leaves clear space between the two groups
        st, sti = chain([Box("Stress", "ext"),
                         Box("Stress sensitivities & implementation", "ext", extra="Automatic Differentiation")],
                        0, gaps=[g1], x_left=-INNER)
        eig, buc, nl = chain([Box("Eigenfrequency", "ext", dashed=True),
                              Box("Buckling", "ext", extra="Augmented Lagrangian & SDP, Verification"),
                              Box("Nonlinear mechanics", "ext", dashed=True)], 0, gaps=[g1, g1], x_right=INNER)
        y2 = -(BOX_H + 0.62)
        row2 = spread([Box("Heat", "ext"), Box("Truss", "ext"), Box("Multi-material", "ext"),
                       Box("Stochastic design", "ext", extra="Augmented Lagrangian"),
                       Box("Manufacturability", "ext", dashed=True)], y2)
        ext = make_band("ext", "Extensions and applications", VGroup(
            st, sti, eig, buc, nl, *row2, link(st, sti), link(buc, eig), link(buc, nl)),
            note="each assumes the bands above, except the two optional ones")

        # --- Practice and reference ---------------------------------------------
        read, ex, hist = chain([Box("Reading a Result", "prc"), Box("Examples in the Software", "prc"),
                                Box("History", "prc", dashed=True)], 0, gaps=[GAP, 0.9], x_left=-INNER)
        lines = ["Arrow: read first.", "Dashed box: reference or optional.",
                 "+ name: also needs that chapter from another band."]
        step = T("Hg", 13).height + 0.1
        legend = VGroup()
        for k, line in enumerate(lines):  # fixed line pitch: each label is centred on its line box
            lab = label(line, 13, MUTED)
            lab.shift([-lab.get_left()[0], (1 - k) * step, 0])
            legend.add(lab)
        legend.shift([INNER - legend.get_right()[0], 0, 0])
        prc = make_band("prc", "Practice and reference", VGroup(read, ex, hist, legend, link(read, ex)))

        # --- Sanity: no two boxes in a band overlap or leave the band --------------
        groups = [(math_, fea, sol, ver), (prob, mat, fil), (sens, opt, mma, ipopt, ipm, ad, al, prac, tobs),
                  (ls, lsb, lsc, lsd, lse), (fmf, fmm, fmc), (st, sti, eig, buc, nl, *row2), (read, ex, hist)]
        for grp in groups:
            for k, p in enumerate(grp):
                if max(abs(p.box.get_left()[0]), abs(p.box.get_right()[0])) > BAND_W / 2 - 0.15:
                    print("[deps] box leaves band:", p[1])
                for q in grp[k + 1:]:
                    if (abs(p.box.get_center()[1] - q.box.get_center()[1]) < BOX_H and
                            p.box.get_left()[0] < q.box.get_right()[0] + 0.3 and
                            q.box.get_left()[0] < p.box.get_right()[0] + 0.3):
                        print("[deps] boxes closer than 0.3 in a band")

        # --- Stack the bands -------------------------------------------------------
        bands = [fnd, den, der, lvl, fmp, ext, prc]
        y = 0.0
        for b in bands:
            b.shift(UP * (y - b[0].get_top()[1]))
            y = b[0].get_bottom()[1] - BAND_GAP
        allg = VGroup(*bands)
        h = allg.height
        print(f"[deps] content {allg.width:.2f} x {h:.2f}; frame 16 x {config.frame_height}")
        allg.move_to(ORIGIN)
        if h > config.frame_height - 0.2:
            allg.scale((config.frame_height - 0.2) / h)
        self.add(allg)
