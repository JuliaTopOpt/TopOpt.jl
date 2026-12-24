"""Chapter dependency map for the preface (index.qmd).

Hand-placed instead of an automatic graph layout, so that each part of the book
is one band and the arrows inside a band never cross. Prerequisites from
another band are written under the box ("+ ...") instead of drawn as long
arrows across the figure.
"""

from __future__ import annotations

import sys
from pathlib import Path

from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

config.frame_width = 16.0
config.frame_height = 13.4

BOX_H = 0.62
PARTS = {
    "fnd": ("#EFF6FF", BLUE),
    "den": (GREEN_BG, GREEN),
    "der": (AMBER_BG, AMBER),
    "lvl": ("#F5F3FF", PURPLE),
    "fmp": ("#F0FDFA", TEAL),
    "ext": ("#FFF1F2", ROSE),
    "prc": (PANEL, MUTED),
}


def box(label, x, y, part, dashed=False, extra=None, width=None):
    fill, stroke = PARTS[part]
    text = T(label, 17, INK)
    w = width or max(1.5, text.width + 0.45)
    rect = RoundedRectangle(
        width=w,
        height=BOX_H,
        corner_radius=0.1,
        fill_color=fill,
        fill_opacity=1,
        stroke_color=stroke,
        stroke_width=2.2,
    )
    if dashed:
        rect = DashedVMobject(rect, num_dashes=40, dashed_ratio=0.6)
        bg = RoundedRectangle(
            width=w, height=BOX_H, corner_radius=0.1, fill_color=fill, fill_opacity=1, stroke_width=0
        )
        rect = VGroup(bg, rect)
    rect.move_to([x, y, 0])
    text.move_to(rect.get_center())
    g = VGroup(rect, text)
    if extra:
        tag = T("+ " + extra, 13, stroke, slant=ITALIC)
        tag.next_to(rect, DOWN, buff=0.06)
        g.add(tag)
    g.box = rect
    return g


def link(a, b, dashed=False):
    """Arrow from box a to box b: side to side if they are apart horizontally,
    otherwise bottom to top."""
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
    a_ = Arrow(start, end, buff=0.04, color=MUTED, stroke_width=3, tip_length=0.15,
               max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=20)
    if dashed:
        a_ = DashedVMobject(a_, num_dashes=12)
    return a_


def band(y_top, y_bot, part, title, note=None):
    fill, stroke = PARTS[part]
    rect = RoundedRectangle(
        width=15.4, height=y_top - y_bot, corner_radius=0.16, fill_color=fill,
        fill_opacity=0.35, stroke_color=stroke, stroke_width=1.2, stroke_opacity=0.6,
    ).move_to([0, (y_top + y_bot) / 2, 0])
    t = T(title, 16, stroke, BOLD).move_to([-7.5, y_top - 0.2, 0], aligned_edge=LEFT)
    g = VGroup(rect, t)
    if note:
        n = T(note, 13, stroke, slant=ITALIC).move_to([7.5, y_top - 0.2, 0], aligned_edge=RIGHT)
        g.add(n)
    return g


class ChapterDependencies(Scene):
    def construct(self):
        self.camera.background_color = BG
        mob = []

        # Bands, top to bottom in reading order.
        mob += [
            band(5.9, 4.0, "fnd", "Foundations"),
            band(3.9, 2.8, "den", "Density-based topology optimization"),
            band(2.7, 0.35, "der", "Derivatives and optimizers"),
            band(0.25, -1.85, "lvl", "Level-set method",
                 "optional; the extensions below do not need it"),
            band(-1.95, -3.1, "fmp", "Feature mapping",
                 "optional; the extensions below do not need it"),
            band(-3.2, -5.85, "ext", "Extensions and applications",
                 "each assumes the bands above, except the two optional ones"),
            band(-5.95, -7.15, "prc", "Practice and reference"),
        ]

        # Foundations: FEA forks into two reference chapters.
        math_ = box("Mathematical Background", -4.3, 4.95, "fnd")
        fea = box("Finite-Element Analysis", -0.4, 4.95, "fnd")
        sol = box("Linear Solvers", 4.2, 5.4, "fnd", dashed=True)
        ver = box("Physics Variants & Verification", 4.2, 4.5, "fnd", dashed=True)
        # Density
        prob = box("The Standard Problem", -3.4, 3.25, "den")
        mat = box("From Density to Stiffness", 0.5, 3.25, "den")
        fil = box("Filters and Projections", 4.5, 3.25, "den")
        # Derivatives and optimizers (two rows)
        y1, y2 = 2.0, 0.95
        sens = box("Sensitivities", -5.6, y1, "der")
        opt = box("Optimality conditions", -2.7, y1, "der")
        mma = box("Gradient, SQP, MMA", 0.5, y1, "der")
        ipopt = box("Ipopt", 3.1, y1, "der")
        ipm = box("Native interior point", 5.7, y1, "der", dashed=True)
        ad = box("Automatic Differentiation", -5.6, y2, "der")
        al = box("Augmented Lagrangian & SDP", -1.3, y2, "der")
        prac = box("Practical guide", 2.3, y2, "der", extra="Filters")
        tobs = box("TOBS (binary)", 5.3, y2, "der", dashed=True)
        # Level set: a diamond, the two middle chapters are independent.
        ls = box("Foundations", -4.6, -0.8, "lvl", extra="Ipopt")
        lsb = box("Boundary evolution", -1.2, -0.35, "lvl")
        lsc = box("Nodal map", -1.2, -1.3, "lvl", extra="Automatic Differentiation")
        lsd = box("Connections", 2.3, -0.8, "lvl")
        lse = box("Implementation", 5.3, -0.8, "lvl")
        # Feature mapping: a chain; the comparison also uses the level-set foundations.
        fmf = box("Foundations & capsules", -4.3, -2.6, "fmp", extra="Automatic Differentiation")
        fmm = box("Moving morphable components & voids", 0.0, -2.6, "fmp")
        fmc = box("Comparison", 4.3, -2.6, "fmp", extra="Level-set foundations")
        # Extensions (two rows)
        y1, y2 = -4.0, -5.1
        st = box("Stress", -6.6, y1, "ext")
        sti = box("Stress sensitivities & implementation", -3.3, y1, "ext",
                  extra="Automatic Differentiation")
        eig = box("Eigenfrequency", 1.15, y1, "ext", dashed=True)
        buc = box("Buckling", 3.6, y1, "ext", extra="Augmented Lagrangian & SDP, Verification")
        nl = box("Nonlinear mechanics", 6.2, y1, "ext", dashed=True)
        heat = box("Heat", -6.5, y2, "ext")
        tr = box("Truss", -4.75, y2, "ext")
        mm = box("Multi-material", -2.7, y2, "ext")
        sto = box("Stochastic design", -0.05, y2, "ext", extra="Augmented Lagrangian")
        man = box("Manufacturability", 3.6, y2, "ext", dashed=True)
        # Practice
        read = box("Reading a Result", -6.0, -6.6, "prc")
        ex = box("Examples in the Software", -2.45, -6.6, "prc")
        hist = box("History", 1.0, -6.6, "prc", dashed=True)

        boxes = [math_, fea, sol, ver, prob, mat, fil, sens, opt, mma, ipopt, ipm, ad, al,
                 prac, tobs, ls, lsb, lsc, lsd, lse, st, sti, buc, nl, eig, heat, tr, mm,
                 sto, man, fmf, fmm, fmc, read, ex, hist]
        arrows = [
            link(math_, fea), link(fea, sol), link(fea, ver),
            link(prob, mat), link(mat, fil),
            link(sens, opt), link(opt, mma), link(mma, ipopt), link(ipopt, ipm),
            link(sens, ad), link(mma, al), link(mma, prac), link(prac, tobs),
            link(ls, lsb), link(ls, lsc), link(lsb, lsd), link(lsc, lsd), link(lsd, lse),
            link(fmf, fmm), link(fmm, fmc),
            link(st, sti), link(buc, eig), link(buc, nl),
            link(read, ex),
        ]
        content = Group(*mob, *arrows, *boxes)

        legend = VGroup(
            T("Arrow: read first.", 13, MUTED),
            T("Dashed box: reference or optional.", 13, MUTED),
            T("+ name: also needs that chapter from another band.", 13, MUTED),
        ).arrange(DOWN, buff=0.08, aligned_edge=LEFT).move_to([5.25, -6.6, 0])
        content.add(legend)
        content.shift(UP * 0.6)
        self.add(content)
