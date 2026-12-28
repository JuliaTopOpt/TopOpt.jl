"""The whole finite-element pipeline on the body of fig-bvp, in one animation.

Domain → mesh → element stiffness by quadrature → assembly → load assembly → Dirichlet DOFs →
partition → substitution → solve. All numbers come from julia_out/pipeline.json, written by
pipeline_data.jl with TopOpt.jl (InpStiffness, plane strain, E = 1, ν = 0.3, unit pressure).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import os
import re
import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

D = json.loads((Path(__file__).resolve().parent / "julia_out" / "pipeline.json").read_text())
NODES = np.array(D["nodes"])
ELEMS = [list(e) for e in D["elems"]]            # 1-based node numbers, counter-clockwise
KES = [np.array(k) for k in D["Kes"]]
K = np.array(D["K"])
F = np.array(D["f"])
U = np.array(D["u"])
R = np.array(D["r"])
PDOFS = [d - 1 for d in D["pdofs"]]               # 0-based
LOADED = list(D["loaded"])
FE = {int(k): np.array(v) for k, v in D["fe"].items()}
PARTIAL = [np.array(p) for p in D["partial"]]
DETJ = [float(v) for v in D["detJ"]]
GXI = np.array(D["gauss_xi"])
TH = D["theta"]
NN = len(NODES)
ND = 2 * NN
FDOFS = [d for d in range(ND) if d not in PDOFS]
PERM = FDOFS + PDOFS                              # new position i holds old DOF PERM[i]
NEWPOS = {old: new for new, old in enumerate(PERM)}

KMAX = float(np.abs(K).max())
FMAX = float(np.abs(F).max())
POS, NEG = ManimColor(ORANGE), ManimColor(BLUE)
CUE = "#DC2626"                                   # attention box around a local change


def heat(v, vmax):
    """Diverging colour: blue negative, orange positive, square-root scale so small entries show."""
    t = float(np.clip(v / vmax, -1, 1))
    s = np.sqrt(abs(t))
    return interpolate_color(ManimColor("#FFFFFF"), POS if t > 0 else NEG, 0.12 + 0.88 * s)


def blob(th):
    r = 1 + 0.18 * np.cos(2 * th) + 0.08 * np.sin(3 * th)
    return np.array([1.45 * r * np.cos(th), r * np.sin(th)])


def gdofs(e):
    return [2 * (n - 1) + k for n in ELEMS[e] for k in (0, 1)]


def q4_shape(xi, eta):
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])


# --- placements -----------------------------------------------------------------------------
BIG_C, BIG_S = np.array([-0.4, 0.05, 0.0]), 1.75
SM_C, SM_S = np.array([-4.75, 1.3, 0.0]), 0.85
CS = 0.135                                        # global matrix cell
K0 = np.array([0.75, 2.3, 0.0])                   # top-left corner of the global matrix
UX, FX = K0[0] + ND * CS + 0.62, K0[0] + ND * CS + 1.5
REF_C, REF_H = np.array([-3.75, -0.68, 0.0]), 0.55   # reference square centre, half side
PHYS_C, PHYS_S = np.array([-5.9, -0.68, 0.0]), 1.15
KE_C, KE_CS = np.array([-1.4, -1.5, 0.0]), 0.28

# Until the global matrix is needed (assembly of element 1) the mesh and the element workspace sit
# LAYOUT_DX to the right, centred in the frame; show_matrix() slides them back and brings in K.
LAYOUT_DX = np.array([2.6, 0.0, 0.0])
SM_C, REF_C, PHYS_C, KE_C = SM_C + LAYOUT_DX, REF_C + LAYOUT_DX, PHYS_C + LAYOUT_DX, KE_C + LAYOUT_DX
# PIPELINE_FRAGMENT=element renders only the element step (reference square, shape functions,
# quadrature) for the chapter, ending before the global matrix appears.
FRAG = os.environ.get("PIPELINE_FRAGMENT", "")


def Pbig(x):
    return BIG_C + BIG_S * np.array([x[0], x[1], 0.0])


def Psm(x):
    return SM_C + SM_S * np.array([x[0], x[1], 0.0])


def kpos(r, c):
    return K0 + np.array([(c + 0.5) * CS, -(r + 0.5) * CS, 0.0])


def vpos(x, r):
    return np.array([x, K0[1] - (r + 0.5) * CS, 0.0])


def ref_pt(xi):
    return REF_C + REF_H * np.array([xi[0], xi[1], 0.0])


def phys_map(e):
    xs = NODES[[n - 1 for n in ELEMS[e]]]
    c = xs.mean(0)
    return lambda x: PHYS_C + PHYS_S * np.array([x[0] - c[0], x[1] - c[1], 0.0])


def ke_pos(a, b):
    return KE_C + np.array([(b - 3.5) * KE_CS, -(a - 3.5) * KE_CS, 0.0])


def shape_tile(a, side):
    n = 40
    g = np.linspace(-1, 1, n)
    img = np.zeros((n, n, 3))
    lo, hi = np.array([255, 255, 255.0]), np.array([0x25, 0x63, 0xEB], float)
    for i, eta in enumerate(g[::-1]):
        for j, xi in enumerate(g):
            img[i, j] = lo + q4_shape(xi, eta)[a] * (hi - lo)
    im = ImageMobject(img.astype(np.uint8))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    im.height = side
    return im


DY = 0.45                   # camera shift: world y = 4 − DY is the top of the frame
STEP_Y = 3.05               # step label height (world coordinates)
# final place of the colour legend (below K), offset from its original spot so that its caption
# stays clear of the "rows, columns: global DOF numbers" note under Kₑ
CB_D = np.array([1.0, -0.45, 0.0])
TEXT_HOLD = 3.0   # seconds a written sentence stays (after it is fully written) before it may be erased


class FEAPipeline(Scene):
    def step(self, text):
        self.marks.append((round(self.renderer.time, 2), text))
        new = T(text, 21, BLUE, BOLD)
        if new.width > 6.9:
            new.scale_to_fit_width(6.9)
        new.move_to(self._step_at)
        if self._step_at[0] < 0:
            new.align_to(np.array([-6.95, 0, 0]), LEFT)
        if self._step is not None:
            self.hold_text()
            self.play(FadeOut(self._step), run_time=0.3)
        self._step = new
        self.write_out(new, text)
        self.wait(0.4)

    def write_out(self, mob, text):
        """Write text at reading pace inside a red box: when the sentence is written, it has been read."""
        box = SurroundingRectangle(mob, color=CUE, buff=0.08, stroke_width=3.5, corner_radius=0.06)
        plain = re.sub(r"\$[^$]*\$", "xxx", text)
        self.play(Create(box), run_time=0.35)
        self.play(Write(mob, rate_func=linear, run_time=max(0.8, len(plain) / 17)))
        self.play(FadeOut(box), run_time=0.3)
        self._written_at = self.renderer.time

    def hold_text(self, hold=TEXT_HOLD):
        """Before erasing written text, make sure it has stayed on screen for `hold` seconds."""
        left = getattr(self, "_written_at", -1e9) + hold - self.renderer.time
        if left > 0:
            self.wait(left)

    def cue(self, mob, hold=0.5, fast=False):
        """Draw a red box around a local change, hold it briefly, then remove it."""
        box = SurroundingRectangle(mob, color=CUE, buff=0.08, stroke_width=3.5, corner_radius=0.06)
        self.play(Create(box), run_time=0.3 if fast else 0.55)
        self.wait(0.2 if fast else hold)
        self.play(FadeOut(box), run_time=0.25 if fast else 0.35)

    def note(self, text, at=None, size=17, color=INK):
        new = M(text, size, color) if "$" not in text else TL(text, size, color)
        new.move_to(at if at is not None else [0, -3.72 - DY, 0])
        if new.get_bottom()[1] < -3.9 - DY:              # keep descenders clear of the frame edge
            new.shift(UP * (-3.9 - DY - new.get_bottom()[1]))
        if self._note is not None:
            self.hold_text()
            self.play(FadeOut(self._note), run_time=0.25)
        self._note = new
        self.write_out(new, text)
        return new

    def clear_note(self):
        if self._note is not None:
            self.hold_text()
            self.play(FadeOut(self._note), run_time=0.25)
            self._note = None

    def construct(self):
        self.camera.background_color = BG
        self._step, self._note = None, None
        self.marks = []                                   # step start times, for the chapter fragments
        self._step_at = np.array([0, STEP_Y, 0])
        # no title or subtitle (they are in the figure caption); the frame is shifted down by DY so that
        # the freed top band is used and the bottom band keeps the notes
        self.camera.frame_center = np.array([0.0, -DY, 0.0])
        self.hdr = VGroup()
        if FRAG:
            self.next_section("before", skip_animations=True)
        self.domain()
        self.mesh()
        self.matrix_frame()
        self.assemble()
        self.loads()
        self.dirichlet()
        self.partition()
        self.substitute()
        self.marks.append((round(self.renderer.time, 2), "end"))
        if not FRAG:
            Path(__file__).with_name("pipeline_marks.json").write_text(json.dumps(self.marks, ensure_ascii=False, indent=1))

    # ------------------------------------------------------------------------------------------
    def domain(self):
        self.step("1 · The domain and its boundary conditions")
        th = np.linspace(0, 2 * np.pi, 241)
        out = [Pbig(blob(t)) for t in th]
        self.body = VMobject(color=INK, stroke_width=3, fill_color="#EFF6FF", fill_opacity=1).set_points_as_corners(out)
        left = [Pbig(blob(t)) for t in np.linspace(TH[2], TH[3], 40)]
        right = [Pbig(blob(t)) for t in np.linspace(TH[0], TH[1], 40)]
        gd = VMobject(color=INK, stroke_width=7).set_points_as_corners(left)
        hatch = VGroup(*[Line(p, p + np.array([-0.28, -0.18, 0]), color=INK, stroke_width=2) for p in left[::5]])
        gn = VMobject(color=ORANGE, stroke_width=6).set_points_as_corners(right)
        arrows = VGroup()
        for t in np.linspace(TH[0], TH[1], 6):
            p = blob(t)
            dp = blob(t + 1e-3) - blob(t - 1e-3)
            n = np.array([dp[1], -dp[0]]) / np.linalg.norm(dp)       # outward normal
            a = Pbig(p)
            arrows.add(arrow(a + 0.7 * np.array([n[0], n[1], 0]), a + 0.05 * np.array([n[0], n[1], 0]), ORANGE, 3.5, 0.13))
        self.bc_labels = VGroup(
            TL(r"$\Gamma_D$: $u=0$ (clamped)", 20, INK).move_to(Pbig(blob(np.pi)) + np.array([0.7, 2.0, 0])),
            TL(r"$\Gamma_N$: pressure $p=1$", 20, ORANGE).move_to(Pbig(blob(0.0)) + np.array([0.2, 2.0, 0])),
            TX(r"\Omega", 30, INK).move_to(Pbig([0.0, 0.0])),
        )
        self.world = VGroup(self.body, gd, hatch, gn, arrows, self.bc_labels)
        self.gd_curve, self.hatch, self.gn_curve, self.p_arrows = gd, hatch, gn, arrows
        self.play(FadeIn(self.body), run_time=0.8)
        self.play(Create(gd), FadeIn(hatch), run_time=0.8)
        self.play(Create(gn), FadeIn(arrows), run_time=0.8)
        self.play(FadeIn(self.bc_labels), run_time=0.6)
        self.note("the rest of the boundary is traction-free; no body force here", at=[0, -2.35, 0])
        self.wait(1.2)

    def mesh(self):
        self.step("2 · Mesh it: 8 straight-edged Q4 elements, 15 nodes")
        omega = self.bc_labels[2]
        self.bc_labels.remove(omega)
        self.play(FadeOut(omega), self.body.animate.set_fill(opacity=0.35).set_stroke(opacity=0.35), run_time=0.6)
        polys = VGroup(*[Polygon(*[Pbig(NODES[n - 1]) for n in e], color=INK, stroke_width=2.5,
                                 fill_color="#DBEAFE", fill_opacity=0.9) for e in ELEMS])
        self.play(LaggedStart(*[Create(p) for p in polys], lag_ratio=0.15), run_time=2.0)
        dots = VGroup(*[Dot(Pbig(x), radius=0.06, color=INK) for x in NODES])
        nlab = VGroup()
        nbrs = {i: set() for i in range(NN)}
        for e in ELEMS:
            for k in range(4):
                a, b = e[k] - 1, e[(k + 1) % 4] - 1
                nbrs[a].add(b)
                nbrs[b].add(a)
        for i, x in enumerate(NODES):
            ang = sorted(np.arctan2(*(NODES[j] - x)[::-1]) for j in nbrs[i])
            gaps = [(ang[(k + 1) % len(ang)] - ang[k]) % (2 * np.pi) or 2 * np.pi for k in range(len(ang))]
            k = int(np.argmax(gaps))
            mid = ang[k] + gaps[k] / 2                      # bisector of the widest gap between edges
            lab = T(str(i + 1), 21, INK, BOLD)
            r = 0.17 + 0.5 * max(lab.width, lab.height)
            nlab.add(lab.move_to(Pbig(x) + r * np.array([np.cos(mid), np.sin(mid), 0])))
        elab = VGroup(*[T(f"e{k + 1}", 18, MUTED).move_to(Pbig(NODES[[n - 1 for n in e]].mean(0))) for k, e in enumerate(ELEMS)])
        self.play(FadeIn(dots), FadeIn(nlab), run_time=0.8)
        self.play(FadeIn(elab), run_time=0.5)
        self.note("node n carries two unknowns: DOF 2n−1 (x) and DOF 2n (y), so 30 DOFs in total\n"
                  "straight edges only approximate the curved outline", at=[0, -2.55, 0])
        self.wait(1.2)
        self.polys, self.dots, self.nlab, self.elab = polys, dots, nlab, elab
        self.world.add(polys, dots, nlab, elab)
        self.bring_forward_arrows()
        self.clear_note()
        k = SM_S / BIG_S
        self.play(self.world.animate.scale(k, about_point=BIG_C).shift(SM_C - BIG_C), run_time=1.4)
        self._step_at = np.array([0.0, STEP_Y, 0])         # centred until the global matrix appears
        self.play(self._step.animate.move_to(self._step_at), run_time=0.4)

    def bring_forward_arrows(self):
        for m in (self.gd_curve, self.hatch, self.gn_curve, self.p_arrows):
            self.world.remove(m)
            self.world.add(m)
        self.remove(self.gd_curve, self.hatch, self.gn_curve, self.p_arrows)
        self.add(self.gd_curve, self.hatch, self.gn_curve, self.p_arrows)

    def matrix_frame(self):
        frame = Rectangle(width=ND * CS, height=ND * CS, stroke_color=AXIS, stroke_width=1.5)
        frame.move_to(K0 + np.array([ND * CS / 2, -ND * CS / 2, 0]))
        lines = VGroup(*[Line(kpos(-0.5, 2 * i - 0.5), kpos(ND - 0.5, 2 * i - 0.5), color=GRID, stroke_width=0.8) for i in range(1, NN)],
                       *[Line(kpos(2 * i - 0.5, -0.5), kpos(2 * i - 0.5, ND - 0.5), color=GRID, stroke_width=0.8) for i in range(1, NN)])
        self.rlab = VGroup(*[T(str(i + 1), 16, MUTED).move_to(kpos(2 * i + 0.5, -0.5) + LEFT * 0.2) for i in range(NN)])
        self.clab = VGroup(*[T(str(i + 1), 16, MUTED).move_to(kpos(-0.5, 2 * i + 0.5) + UP * 0.17) for i in range(NN)])
        for lab in self.clab[9:]:
            lab.scale(0.8)
        title = T("global K (30 × 30)", 18, INK, BOLD).move_to(K0 + np.array([ND * CS / 2, 0.47, 0]))
        axis_note = T("rows and columns: node 1–15, two DOFs (x, y) each", 15, MUTED)
        axis_note.move_to(K0 + np.array([ND * CS / 2, -ND * CS - 0.3, 0]))
        uf = VGroup(*[Rectangle(width=CS, height=ND * CS, stroke_color=AXIS, stroke_width=1.5).move_to(vpos(x, (ND - 1) / 2)) for x in (UX, FX)])
        ulab = VGroup(TX("u", 22).move_to([UX, K0[1] + 0.3, 0]), TX("f", 22).move_to([FX, K0[1] + 0.3, 0]),
                      TX("=", 24).move_to([(UX + FX) / 2, K0[1] - ND * CS / 2, 0]))
        # colour scale
        n = 60
        bar = VGroup(*[Rectangle(width=2.6 / n, height=0.16, stroke_width=0, fill_opacity=1,
                                 fill_color=heat(KMAX * np.sign(t) * t * t, KMAX)).move_to([1.35 + 2.6 * (i + 0.5) / n + CB_D[0], -2.85 + CB_D[1], 0])
                       for i, t in enumerate(np.linspace(-1, 1, n))])
        btick = VGroup(T(f"−{KMAX:.2f}", 15, MUTED).move_to([1.35, -3.12, 0]), T("0", 15, MUTED).move_to([2.65, -3.12, 0]),
                       T(f"+{KMAX:.2f}", 15, MUTED).move_to([3.95, -3.12, 0]),
                       T("entry colour (square-root scale), same for K and Kₑ", 15, MUTED).move_to([2.65, -2.6, 0]))
        btick.shift(CB_D)
        self.kframe = VGroup(frame, lines, self.rlab, self.clab, title, uf, ulab)
        self.kparts = (frame, lines, title, self.rlab, self.clab, axis_note, uf, ulab)
        # while only K_e exists, the legend sits beside it
        self.cb_caption_late = btick[3].copy()
        btick[3].become(T("entry colour of Kₑ\n(square-root scale)", 15, MUTED).move_to(btick[3]).shift(UP * 0.15))
        self.cb_shift = np.array([KE_C[0] + 3.3 - 2.65, 1.0, 0]) - CB_D   # beside Kₑ while K is not shown
        VGroup(bar, btick).shift(self.cb_shift)
        self.colorbar = VGroup(bar, btick)
        self.cbar_shown = False
        self.axis_note = axis_note
        self.kcells = {}
        self.kacc = np.zeros((ND, ND))
        self.fcells = {}

    # ------------------------------------------------------------------------------------------
    def show_matrix(self):
        """Slide the mesh and the element workspace left, then bring in the global K, u and f."""
        global SM_C, REF_C, PHYS_C, KE_C
        keep = {id(m) for k in (self.hdr, self._step, self.colorbar) for m in k.get_family()}
        movers = [m for m in self.mobjects if id(m) not in keep]
        self._step_at = np.array([-4.0, STEP_Y, 0])
        step_t = self._step.copy().align_to(np.array([-6.95, 0, 0]), LEFT).set_y(STEP_Y)
        self.play(*[m.animate.shift(-LAYOUT_DX) for m in movers], self._step.animate.move_to(step_t), run_time=1.5)
        SM_C, REF_C, PHYS_C, KE_C = SM_C - LAYOUT_DX, REF_C - LAYOUT_DX, PHYS_C - LAYOUT_DX, KE_C - LAYOUT_DX
        # move the legend to its final place below K first, so it never overlaps the matrix
        bar, btick = self.colorbar
        self.play(bar.animate.shift(-self.cb_shift), btick[:3].animate.shift(-self.cb_shift),
                  Transform(btick[3], self.cb_caption_late), run_time=1.0)
        self.cue(btick[3], fast=True)
        frame, lines, title, rlab, clab, axis_note, uf, ulab = self.kparts
        self.play(FadeIn(frame), FadeIn(lines), FadeIn(title), FadeIn(rlab), FadeIn(clab), run_time=0.9)
        self.play(FadeIn(axis_note), FadeIn(uf), FadeIn(ulab), run_time=0.6)

    def assemble(self):
        if FRAG == "element":
            self.next_section("element")
        self.step("3 · Element stiffness by quadrature, then assembly")
        self.ref_group = None
        for e in range(len(ELEMS)):
            self.element(e, detail=2 if e == 0 else (1 if e == 1 else 0))
        if self.ref_group is not None:
            self.play(FadeOut(self.ref_group), run_time=0.5)
        nnz = int((np.abs(K) > 0).sum())
        self.note(f"assembled: {nnz} of {ND * ND} entries are nonzero; an entry is nonzero only if its two DOFs share an element")
        self.wait(1.2)
        self.clear_note()

    def element(self, e, detail):
        rt = {2: 1.0, 1: 0.6, 0: 0.35}[detail]
        nodes = ELEMS[e]
        dofs = gdofs(e)
        hl = self.polys[e].copy().set_fill(PURPLE, 0.45).set_stroke(PURPLE, 4)
        self.play(FadeIn(hl), run_time=0.4 * rt)
        # pull the element out, then show it on the reference square
        pm = phys_map(e)
        phys = Polygon(*[pm(NODES[n - 1]) for n in nodes], color=BLUE, stroke_width=3, fill_color="#DBEAFE", fill_opacity=1)
        plab = VGroup(*[T(f"{a + 1}", 16, ROSE, BOLD).move_to(pm(NODES[n - 1]) + 0.22 * normalize(pm(NODES[n - 1]) - PHYS_C))
                        for a, n in enumerate(nodes)])
        pcap = T(f"element {e + 1}\nnodes {', '.join(map(str, nodes))}", 16, BLUE).move_to(PHYS_C + np.array([0.0, -1.05, 0]))
        moving = self.polys[e].copy().set_fill(BLUE, 0.3).set_stroke(BLUE, 3)
        self.play(Transform(moving, phys), run_time=0.9 * rt)
        self.remove(moving)
        self.add(phys)
        self.play(FadeIn(plab), FadeIn(pcap), run_time=0.4 * rt)
        if self.ref_group is None:
            sq = Square(2 * REF_H, color=INK, stroke_width=2.5, fill_color="#F1F5F9", fill_opacity=1).move_to(REF_C)
            corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            rl = VGroup(*[T(str(a + 1), 16, ROSE, BOLD).move_to(ref_pt(c) + 0.22 * np.array([c[0], c[1], 0]) / np.sqrt(2) * 1.2)
                          for a, c in enumerate(corners)])
            axes = VGroup(TX(r"\xi", 20, MUTED).move_to(REF_C + np.array([REF_H + 0.26, -0.25, 0])),
                          TX(r"\eta", 20, MUTED).move_to(REF_C + np.array([0, REF_H + 0.32, 0])),
                          T("reference", 16, MUTED).move_to(REF_C + np.array([0, -REF_H - 0.22, 0])))
            amap = Arrow(REF_C + np.array([-REF_H - 0.1, 0.0, 0]), PHYS_C + np.array([0.88, 0.0, 0]), buff=0, color=PURPLE,
                         stroke_width=3, max_tip_length_to_length_ratio=0.25)
            mlab = TX(r"x(\xi)", 18, PURPLE).next_to(amap, UP, buff=0.06)
            tiles = Group()
            tx0 = -6.55 + LAYOUT_DX[0]
            for a in range(4):
                c = np.array([tx0 + 0.82 * a, -2.42, 0])
                t = shape_tile(a, 0.55).move_to(c)
                fr = Square(0.55, color=AXIS, stroke_width=1.2).move_to(c)
                nd = Dot(c + 0.275 * np.array([corners[a][0], corners[a][1], 0]), radius=0.05, color=ROSE)
                tiles.add(Group(t, fr, nd, TX(f"M_{a + 1}", 18, INK).move_to(c + np.array([0, -0.5, 0]))))
            if detail == 2:
                self.play(FadeIn(sq), FadeIn(rl), FadeIn(axes), run_time=0.7)
                self.play(GrowArrow(amap), FadeIn(mlab), run_time=0.7)
                self.play(LaggedStart(*[FadeIn(t) for t in tiles], lag_ratio=0.3), run_time=1.6)
                self.note(r"$x(\xi)=\sum_a M_a(\xi)\,x_a$ maps the reference square onto the element;  "
                          r"$M_a$: 1 (blue) at node $a$, 0 (white) at the other three", at=[0, -3.78 - DY, 0], size=16)
                self.wait(1.2)
                xs1 = NODES[[n - 1 for n in nodes]]
                tt = ValueTracker(0.0)

                def xi_path(t):
                    if t < 1:
                        return 0.72 * np.array([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
                    s_ = t - 1                            # then corner to corner along the diagonal
                    return np.array([-0.8 + 1.6 * s_, -0.8 + 1.6 * s_])

                rdot = always_redraw(lambda: Dot(ref_pt(xi_path(tt.get_value())), radius=0.07, color=PURPLE))
                pdot = always_redraw(lambda: Dot(pm(q4_shape(*xi_path(tt.get_value())) @ xs1), radius=0.07, color=PURPLE))
                rtr = TracedPath(rdot.get_center, stroke_color=PURPLE, stroke_width=2.5)
                ptr = TracedPath(pdot.get_center, stroke_color=PURPLE, stroke_width=2.5)
                self.add(rtr, ptr, rdot, pdot)
                self.note(r"a point at $\xi$ in the reference square lands at $x(\xi)$ in the element: they move together",
                          at=[0, -3.78 - DY, 0], size=16)
                self.play(tt.animate.set_value(1.0), run_time=5.0, rate_func=linear)
                self.wait(0.5)
                self.play(tt.animate.set_value(2.0), run_time=3.0, rate_func=linear)
                self.wait(2.0)
                rdot.clear_updaters()
                pdot.clear_updaters()
                rtr.clear_updaters()
                ptr.clear_updaters()
                self.play(FadeOut(rdot), FadeOut(pdot), FadeOut(rtr), FadeOut(ptr), run_time=0.6)
                self.clear_note()
            self.ref_group = Group(sq, rl, axes, amap, mlab, tiles)
        # Gauss points on the reference square and their images
        gref = VGroup(*[Dot(ref_pt(x), radius=0.06, color=ROSE) for x in GXI])
        xs = NODES[[n - 1 for n in nodes]]
        gphys = VGroup(*[Dot(pm(q4_shape(*x) @ xs), radius=0.06, color=ROSE) for x in GXI])
        if detail == 2:
            self.note(r"$K_e=\sum_{q=1}^{4} w_q\,B_q^{\mathsf T} C\,B_q\,\det J_q$ at 2 × 2 Gauss points (red; $w_q=1$, $\xi_q=\pm1/\sqrt3$)",
                      at=[0, -3.78 - DY, 0], size=16)
            self.play(FadeIn(gref), run_time=0.5)
            self.play(FadeIn(gphys), run_time=0.5)
        else:
            self.play(FadeIn(gref), FadeIn(gphys), run_time=0.4 * rt)
        # the element matrix, filled Gauss point by Gauss point
        grid = VGroup(*[Square(KE_CS, stroke_color=GRID, stroke_width=0.8).move_to(ke_pos(a, b)) for a in range(8) for b in range(8)])
        dl = [str(d + 1) for d in dofs]
        klab = VGroup(*[T(dl[a], 15, MUTED).move_to(ke_pos(a, -1) + RIGHT * 0.02) for a in range(8)],
                      *[T(dl[b], 15, MUTED).move_to(ke_pos(-1, b) + DOWN * 0.03) for b in range(8)])
        for lab in klab[8:]:
            if lab.width > 0.72 * KE_CS:
                lab.scale_to_fit_width(0.72 * KE_CS)
        ktitle = TL(rf"$K_e$ of element {e + 1}", 17, BLUE).move_to(KE_C + np.array([0, 4 * KE_CS + 0.82, 0]))
        kcap = T("rows, columns: global DOF numbers", 15, MUTED).move_to(KE_C + np.array([0, -4 * KE_CS - 0.22, 0]))
        self.play(FadeIn(grid), FadeIn(klab), FadeIn(ktitle), FadeIn(kcap), run_time=0.5 * rt)

        def cells_of(Mx):
            return VGroup(*[Square(KE_CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(Mx[a, b], KMAX)).move_to(ke_pos(a, b))
                            for a in range(8) for b in range(8)])

        if detail == 2:
            cur = None
            qlab = None
            TQ_CS = 0.2
            tq_c = PHYS_C + np.array([-2.25, -0.2, 0])        # where each Gauss point's own term is shown

            def tq_pos(a, b):
                return tq_c + np.array([(b - 3.5) * TQ_CS, -(a - 3.5) * TQ_CS, 0.0])

            tq_grid = VGroup(*[Square(TQ_CS, stroke_color=GRID, stroke_width=0.6).move_to(tq_pos(a, b)) for a in range(8) for b in range(8)])
            self.play(FadeIn(tq_grid), run_time=0.4)
            prev = np.zeros((8, 8))
            for q in range(4):
                ring = VGroup(Circle(0.13, color=ROSE, stroke_width=3).move_to(gref[q]), Circle(0.13, color=ROSE, stroke_width=3).move_to(gphys[q]))
                self.play(FadeIn(ring), run_time=0.3)
                # this Gauss point's own contribution, grown out of its image in the element
                term = PARTIAL[q] - prev
                prev = PARTIAL[q]
                tcells = VGroup(*[Square(TQ_CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(term[a, b], KMAX)).move_to(tq_pos(a, b))
                                  for a in range(8) for b in range(8)])
                tlab = VGroup(T(f"term of Gauss point {q + 1}", 15, ROSE),
                              TL(r"$w_q B_q^{\mathsf T} C B_q \det J_q$", 15, INK),
                              TL(rf"$w_q=1$,  $\det J_q={DETJ[q]:.3f}$", 15, MUTED)
                              ).arrange(DOWN, buff=0.07).next_to(tq_grid, UP, buff=0.12)
                src = gphys[q].get_center()
                self.play(*[GrowFromPoint(c, src) for c in tcells], FadeIn(tlab), run_time=1.0)
                self.cue(tlab, fast=True)
                self.wait(0.6)
                # the term flies into K_e and is added to the running sum
                fly = tcells.copy()
                self.play(*[fly[8 * a + b].animate.scale(KE_CS / TQ_CS).move_to(ke_pos(a, b)).set_opacity(0.6)
                            for a in range(8) for b in range(8)], run_time=1.0)
                new = cells_of(PARTIAL[q])
                nl = T(f"sum after Gauss pt {q + 1} of 4", 15, ROSE).move_to(KE_C + np.array([0, 4 * KE_CS + 0.53, 0]))
                if cur is None:
                    self.play(FadeIn(new), FadeOut(fly), FadeIn(nl), FadeIn(self.colorbar), run_time=0.8)
                    self.cbar_shown = True
                else:
                    self.play(ReplacementTransform(cur, new), FadeOut(fly), ReplacementTransform(qlab, nl), run_time=0.8)
                self.remove(fly, *fly)
                cur, qlab = new, nl
                self.cue(nl, fast=True)
                self.wait(0.5)
                self.play(FadeOut(ring), FadeOut(tcells), FadeOut(tlab), run_time=0.3)
            self.play(FadeOut(tq_grid), run_time=0.3)
            cells = cur
            self.play(FadeOut(qlab), run_time=0.3)
            self.clear_note()
        else:
            cells = cells_of(KES[e])
            self.play(FadeIn(cells), run_time=0.5 * rt)
        assert np.allclose(PARTIAL[-1], KES[0])
        # assembly: show where the 8 DOFs sit in K, then scatter-add
        bands = VGroup()
        for d in dofs:
            bands.add(Rectangle(width=ND * CS, height=CS, stroke_width=0, fill_color=PURPLE, fill_opacity=0.16).move_to(kpos(d, (ND - 1) / 2)))
            bands.add(Rectangle(width=CS, height=ND * CS, stroke_width=0, fill_color=PURPLE, fill_opacity=0.16).move_to(kpos((ND - 1) / 2, d)))
        nodehl = VGroup(*[self.rlab[n - 1].copy().set_color(PURPLE).scale(1.15) for n in nodes],
                        *[self.clab[n - 1].copy().set_color(PURPLE) for n in nodes])
        if detail == 2:
            self.marks.append((round(self.renderer.time, 2), "3c · assembly"))
            if FRAG == "element":
                self.next_section("after", skip_animations=True)
            self.show_matrix()
        self.play(FadeIn(bands), FadeIn(nodehl), run_time=0.6 * rt)
        if detail == 2:
            self.note("scatter-add: local entry (a, b) goes to global entry (dof[a], dof[b]); entries shared with earlier elements add up",
                      at=[0, -3.78 - DY, 0], size=16)
        flying = cells.copy()
        moves = []
        for a in range(8):
            for b in range(8):
                moves.append(flying[8 * a + b].animate.scale(CS / KE_CS).move_to(kpos(dofs[a], dofs[b])))
        self.play(*moves, run_time=1.3 * rt)
        new_cells = []
        for a in range(8):
            for b in range(8):
                r, c = dofs[a], dofs[b]
                self.kacc[r, c] += KES[e][a, b]
                sqm = Square(CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(self.kacc[r, c], KMAX)).move_to(kpos(r, c))
                if (r, c) in self.kcells:
                    self.remove(self.kcells[(r, c)])
                self.kcells[(r, c)] = sqm
                new_cells.append(sqm)
        self.remove(flying, *flying)
        self.add(*new_cells)
        self.wait(1.2 * rt + (2.0 if detail == 2 else 0))
        if detail == 2:
            self.clear_note()
        self.play(FadeOut(bands), FadeOut(nodehl), FadeOut(hl), FadeOut(phys), FadeOut(plab), FadeOut(pcap),
                  FadeOut(gref), FadeOut(gphys), FadeOut(grid), FadeOut(klab), FadeOut(ktitle), FadeOut(kcap), FadeOut(cells),
                  run_time=0.4 * rt)
        if detail == 2:
            self.wait(0.3)

    # ------------------------------------------------------------------------------------------
    def loads(self):
        self.step("4 · Load assembly: only elements with a loaded edge")
        fframe_note = None
        for k, e1 in enumerate(LOADED):
            e = e1 - 1
            nodes = ELEMS[e]
            edge = (nodes[1], nodes[2])                 # face 2: local nodes 2–3, the right edge
            hl = self.polys[e].copy().set_fill(ORANGE, 0.35).set_stroke(ORANGE, 3)
            eline = Line(Psm(NODES[edge[0] - 1]), Psm(NODES[edge[1] - 1]), color=ORANGE, stroke_width=8)
            self.play(FadeIn(hl), Create(eline), run_time=0.5)
            # pulled-out edge with its pressure, and the 1D reference edge with two hat functions
            pm = phys_map(e)
            a, b = pm(NODES[edge[0] - 1]), pm(NODES[edge[1] - 1])
            phys_edge = Line(a, b, color=ORANGE, stroke_width=6)
            moving = eline.copy()
            self.play(Transform(moving, phys_edge), run_time=0.8)
            self.remove(moving)
            self.add(phys_edge)
            t = normalize(b - a)
            n = np.array([t[1], -t[0], 0])               # outward normal of a counter-clockwise edge
            parr = VGroup(*[arrow(a + s * (b - a) + 0.5 * n, a + s * (b - a) + 0.04 * n, ORANGE, 3, 0.11) for s in (0.1, 0.5, 0.9)])
            elabs = VGroup(T(str(edge[0]), 16, ROSE, BOLD).next_to(a, DOWN, buff=0.08), T(str(edge[1]), 16, ROSE, BOLD).next_to(b, UP, buff=0.08))
            ecap = T(f"edge of element {e + 1}\nnodes {edge[0]}, {edge[1]}", 16, ORANGE).move_to(PHYS_C + np.array([0.0, -1.15, 0]))
            ecap.align_to(np.array([-6.95, 0, 0]), LEFT)
            self.play(FadeIn(parr), FadeIn(elabs), FadeIn(ecap), run_time=0.5)
            # reference edge [−1, 1] and its two hat functions
            L = 1.6
            x0 = REF_C + np.array([-L / 2, -0.45, 0])
            seg = Line(x0, x0 + RIGHT * L, color=INK, stroke_width=3)
            h1 = VMobject(color=BLUE, stroke_width=3.5).set_points_as_corners([x0 + UP * 0.9, x0 + RIGHT * L])
            h2 = VMobject(color=TEAL, stroke_width=3.5).set_points_as_corners([x0, x0 + RIGHT * L + UP * 0.9])
            hl1 = TX("N_1", 18, BLUE).move_to(x0 + np.array([0.0, 1.1, 0]))
            hl2 = TX("N_2", 18, TEAL).move_to(x0 + np.array([L, 1.1, 0]))
            ticks = VGroup(T("−1", 15, MUTED).next_to(x0, DOWN, buff=0.1), T("1", 15, MUTED).next_to(x0 + RIGHT * L, DOWN, buff=0.1))
            gp = VGroup(*[Dot(x0 + RIGHT * (L / 2) * (1 + s / np.sqrt(3)), radius=0.06, color=ROSE) for s in (-1, 1)])
            refl = T("reference edge [−1, 1]", 15, MUTED).move_to(REF_C + np.array([0, -1.05, 0]))
            self.play(Create(seg), FadeIn(ticks), Create(h1), Create(h2), FadeIn(hl1), FadeIn(hl2), run_time=0.8)
            self.play(FadeIn(gp), FadeIn(refl), run_time=0.4)
            if k == 0:
                self.note(r"$f_e=\sum_{q=1}^{2} w_q\,N_q^{\mathsf T}\,\bar t\;\det J_q$  with $\bar t=-p\,n$ (pressure pushes inward)",
                          at=[0, -3.78 - DY, 0], size=16)
            # element load vector (8 entries, only the 4 edge DOFs are nonzero)
            dofs = gdofs(e)
            v = FE[e1]
            col = VGroup(*[Square(KE_CS, stroke_color=GRID, stroke_width=0.8).move_to(ke_pos(a, 3.5)) for a in range(8)])
            vals = VGroup(*[Square(KE_CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(v[a], FMAX)).move_to(ke_pos(a, 3.5)) for a in range(8)])
            nums = VGroup(*[T(f"{v[a]:+.3f}" if abs(v[a]) > 1e-12 else "0", 15, INK if abs(v[a]) > 1e-12 else MUTED)
                            .next_to(ke_pos(a, 3.5), RIGHT, buff=0.25) for a in range(8)])
            dl = VGroup(*[T(str(d + 1), 15, MUTED).next_to(ke_pos(a, 3.5), LEFT, buff=0.22) for a, d in enumerate(dofs)])
            ft = TL(rf"$f_e$ of element {e + 1}", 17, ORANGE).move_to(KE_C + np.array([0, 4 * KE_CS + 0.45, 0]))
            self.play(FadeIn(col), FadeIn(dl), FadeIn(ft), run_time=0.4)
            self.play(FadeIn(vals), FadeIn(nums), run_time=0.6)
            self.wait(1.5)
            # where they go in f, then scatter-add
            bands = VGroup(*[Rectangle(width=CS * 1.6, height=CS, stroke_width=0, fill_color=PURPLE, fill_opacity=0.3).move_to(vpos(FX, d))
                             for d in dofs])
            self.play(FadeIn(bands), run_time=0.4)
            fly = vals.copy()
            self.play(*[fly[a].animate.scale(CS / KE_CS).move_to(vpos(FX, dofs[a])) for a in range(8)], run_time=1.0)
            self.remove(fly, *fly)
            for a, d in enumerate(dofs):
                if abs(v[a]) < 1e-12:
                    continue
                acc = (self.fcells[d][1] if d in self.fcells else 0.0) + v[a]
                sqm = Square(CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(acc, FMAX)).move_to(vpos(FX, d))
                if d in self.fcells:
                    self.remove(self.fcells[d][0])
                self.fcells[d] = (sqm, acc)
                self.add(sqm)
            self.wait(0.8)
            if k == 1:
                shared = edge[0]
                self.note(f"node {shared} lies on both loaded edges: its two contributions add", size=16)
                self.wait(1.2)
            self.play(*[FadeOut(m) for m in (hl, eline, phys_edge, parr, elabs, ecap, seg, ticks, h1, h2, hl1, hl2, gp, refl,
                                             col, vals, nums, dl, ft, bands)], run_time=0.4)
        self.clear_note()
        self.note("f is zero except at the x and y DOFs of the three loaded-edge nodes 13, 14, 15", size=16)
        self.wait(1.2)
        self.clear_note()

    # ------------------------------------------------------------------------------------------
    def dirichlet(self):
        self.step("5 · Dirichlet DOFs: the clamped nodes")
        pn = sorted({d // 2 + 1 for d in PDOFS})
        rings = VGroup(*[Circle(0.13, color=ROSE, stroke_width=3.5).move_to(Psm(NODES[n - 1])) for n in pn])
        gd = self.gd_curve.copy().set_stroke(ROSE, 8)
        self.play(Create(gd), run_time=0.6)
        self.play(FadeIn(rings), run_time=0.4)
        bands = VGroup()
        for d in PDOFS:
            bands.add(Rectangle(width=ND * CS, height=CS, stroke_width=0, fill_color=ROSE, fill_opacity=0.15).move_to(kpos(d, (ND - 1) / 2)))
            bands.add(Rectangle(width=CS, height=ND * CS, stroke_width=0, fill_color=ROSE, fill_opacity=0.15).move_to(kpos((ND - 1) / 2, d)))
        ubands = VGroup(*[Rectangle(width=CS * 1.6, height=CS, stroke_width=0, fill_color=ROSE, fill_opacity=0.35).move_to(vpos(UX, d)) for d in PDOFS])
        # each clamped node, with its stretch of Γ_D, morphs into its two entries of u
        seg = {3: (0.0, 1 / 3), 2: (1 / 3, 2 / 3), 1: (2 / 3, 1.0)}       # the arc runs from node 3 (top) to node 1
        morphs = []
        for k, n in enumerate(pn):
            src = VGroup(gd.get_subcurve(*seg[n]).copy(), rings[k].copy())
            dst = VGroup(ubands[2 * k], ubands[2 * k + 1])
            morphs.append(ReplacementTransform(src, dst))
        self.play(LaggedStart(*morphs, lag_ratio=0.35), run_time=3.0)
        self.remove(*ubands)
        self.add(ubands)
        self.wait(1.5)
        self.play(FadeIn(bands), run_time=0.8)
        self.note(f"nodes {', '.join(map(str, pn))} lie on $\\Gamma_D$: DOFs {PDOFS[0] + 1}–{PDOFS[-1] + 1} are prescribed ($u=0$); "
                  f"the other {len(FDOFS)} are free", size=16)
        self.wait(1.2)
        self.clear_note()
        self.p_marks = VGroup(gd, rings)
        self.p_bands = VGroup(bands, ubands)

    def partition(self):
        self.step("6 · Partition: free DOFs first, prescribed DOFs last")
        self.play(FadeOut(self.p_bands[0]), run_time=0.3)
        anims = []
        for (r, c), sqm in self.kcells.items():
            anims.append(sqm.animate.move_to(kpos(NEWPOS[r], NEWPOS[c])))
        for d, (sqm, _) in self.fcells.items():
            anims.append(sqm.animate.move_to(vpos(FX, NEWPOS[d])))
        for k2, d in enumerate(PDOFS):
            anims.append(self.p_bands[1][k2].animate.move_to(vpos(UX, NEWPOS[d])))
        for i in range(NN):
            anims.append(self.rlab[i].animate.move_to(kpos(NEWPOS[2 * i] + 0.5, -0.5) + LEFT * 0.2))
            anims.append(self.clab[i].animate.move_to(kpos(-0.5, NEWPOS[2 * i] + 0.5) + UP * 0.17))
        self.play(*anims, run_time=2.5)
        nf = len(FDOFS)
        split = VGroup(Line(kpos(nf - 0.5, -0.5), kpos(nf - 0.5, ND - 0.5), color=INK, stroke_width=3),
                       Line(kpos(-0.5, nf - 0.5), kpos(ND - 0.5, nf - 0.5), color=INK, stroke_width=3),
                       Line(vpos(UX - CS / 2, nf - 0.5), vpos(UX + CS / 2, nf - 0.5), color=INK, stroke_width=3),
                       Line(vpos(FX - CS / 2, nf - 0.5), vpos(FX + CS / 2, nf - 0.5), color=INK, stroke_width=3))
        self.play(Create(split), run_time=0.8)
        mid_f, mid_p = (nf - 1) / 2, nf + (ND - nf - 1) / 2
        blabs = VGroup(
            on_bg(TX("K_{ff}", 26, INK).move_to(kpos(mid_f, mid_f))),
            on_bg(TX("K_{fp}", 18, INK).move_to(kpos(mid_f, mid_p))),
            on_bg(TX("K_{pf}", 18, INK).move_to(kpos(mid_p, mid_f))),
            on_bg(TX("K_{pp}", 15, INK).move_to(kpos(mid_p, mid_p))),
            TX("u_f", 18, INK).next_to(vpos(UX, mid_f), LEFT, buff=0.12),
            TX("u_p", 18, ROSE).next_to(vpos(UX, mid_p), LEFT, buff=0.12),
            TX("f_f", 18, INK).next_to(vpos(FX, mid_f), RIGHT, buff=0.12),
            TX("f_p", 18, INK).next_to(vpos(FX, mid_p), RIGHT, buff=0.12),
        )
        self.play(FadeIn(blabs), run_time=0.8)
        self.note(f"same numbers, reordered: {nf} free DOFs (f) first, {ND - nf} prescribed DOFs (p) last", size=16)
        self.wait(1.2)
        self.clear_note()
        self.split, self.blabs = split, blabs

    # ------------------------------------------------------------------------------------------
    def eqrow(self, texs, colors, y, x0=-6.75, gap=0.17, size=30):
        """Separate math pieces on one baseline (aligned by a '|' strut that is then dropped)."""
        row, x = VGroup(), x0
        for t, c in zip(texs, colors):
            m = TX("|" + t, size, c)
            bar = m.submobjects[0]
            m.shift(UP * (y - bar.get_center()[1]))
            m.remove(bar)
            m.shift(RIGHT * (x - m.get_left()[0]))
            x = m.get_right()[0] + gap
            row.add(m)
        return row

    def morph(self, old, new, pairs, fade=(), grow=(), run_time=1.6, arc=0.0):
        """Move pieces old[i] -> new[j] for (i, j) in pairs; fade old[k]; grow new[k]."""
        anims = [Transform(old[i], new[j], path_arc=arc) for i, j in pairs]
        anims += [FadeOut(old[k]) for k in fade] + [FadeIn(new[k]) for k in grow]
        self.play(*anims, run_time=run_time)
        self.remove(*[old[k] for k in range(len(old))])
        self.add(*[new[k] for k in range(len(new))])
        return new

    def substitute(self):
        nf = len(FDOFS)
        Y1, Y2 = -1.35, -2.45
        self.step("7 · Read the blocks as two equations, then substitute $u_p=0$")

        def brect(r0, r1, c0, c1, col):
            return Rectangle(width=(c1 - c0) * CS, height=(r1 - r0) * CS, stroke_color=col, stroke_width=3,
                             fill_color=col, fill_opacity=0.18).move_to((kpos(r0, c0) + kpos(r1 - 1, c1 - 1)) / 2)

        def vrect(x, r0, r1, col):
            return Rectangle(width=CS * 1.3, height=(r1 - r0) * CS, stroke_color=col, stroke_width=3,
                             fill_color=col, fill_opacity=0.18).move_to([x, K0[1] - (r0 + r1) / 2 * CS, 0])

        # block row 1: the free-DOF equations
        src1 = [brect(0, nf, 0, nf, PURPLE), vrect(UX, 0, nf, PURPLE), None, brect(0, nf, nf, ND, PURPLE), vrect(UX, nf, ND, PURPLE),
                None, vrect(FX, 0, nf, PURPLE)]
        row1 = self.eqrow(["K_{ff}", "u_f", "+", "K_{fp}", "u_p", "=", "f_f"], [INK, INK, INK, INK, ROSE, INK, INK], Y1)
        hi = VGroup(*[r for r in src1 if r is not None])
        self.play(FadeIn(hi), run_time=0.8)
        self.note("block row 1 (the free DOFs): multiply out the top row of the partitioned system")
        self.play(*[ReplacementTransform(r.copy(), row1[k]) if r is not None else FadeIn(row1[k]) for k, r in enumerate(src1)],
                  run_time=2.4)
        self.play(FadeOut(hi), run_time=0.5)
        self.wait(1.5)
        # block row 2: the prescribed-DOF equations, with the unknown reactions
        src2 = [brect(nf, ND, 0, nf, TEAL), vrect(UX, 0, nf, TEAL), None, brect(nf, ND, nf, ND, TEAL), vrect(UX, nf, ND, TEAL),
                None, vrect(FX, nf, ND, TEAL)]
        row2 = self.eqrow(["K_{pf}", "u_f", "+", "K_{pp}", "u_p", "=", "f_p"], [INK, INK, INK, INK, ROSE, INK, INK], Y2)
        hi = VGroup(*[r for r in src2 if r is not None])
        self.play(FadeIn(hi), run_time=0.8)
        self.note("block row 2 (the prescribed DOFs): multiply out the bottom row")
        self.play(*[ReplacementTransform(r.copy(), row2[k]) if r is not None else FadeIn(row2[k]) for k, r in enumerate(src2)],
                  run_time=2.4)
        self.play(FadeOut(hi), run_time=0.5)
        self.wait(1.5)
        # row 2 does not hold with the applied load alone: the residual is the reaction
        neq = self.eqrow(["\\neq"], [ROSE], Y2, x0=row2[5].get_left()[0])[0]
        self.play(Transform(row2[5], neq), run_time=1.0)
        self.cue(row2[5])
        self.note("but $u_p$ is prescribed, not solved for: with the applied load $f_p$ alone, row 2 is not satisfied")
        self.wait(1.2)
        full2 = self.eqrow(["K_{pf}", "u_f", "+", "K_{pp}", "u_p", "=", "f_p", "+", "r_p"],
                           [INK, INK, INK, INK, ROSE, INK, INK, INK, GREEN], Y2)
        row2 = self.morph(row2, full2, [(k, k) for k in range(7)], grow=(7, 8), run_time=1.8)
        self.note("define $r_p$ as the residual force needed for equilibrium there: it is the support reaction")
        self.cue(VGroup(row2[7], row2[8]))
        self.wait(2.0)
        # substitute u_p = 0, one row at a time
        up0 = TX("=0", 20, ROSE).next_to(vpos(UX + CS / 2, nf + (ND - nf - 1) / 2), RIGHT, buff=0.08)
        self.play(FadeIn(up0), run_time=0.8)
        self.cue(VGroup(self.blabs[5], up0))
        self.note("the supports are clamped: $u_p=0$")
        for row, Y in ((row1, Y1), (row2, Y2)):
            z = self.eqrow(["0"], [ROSE], Y, x0=row[4].get_left()[0])[0]
            self.play(Transform(row[4], z), run_time=1.2)
            self.cue(row[4], fast=True)
            self.wait(0.5)
        self.note("anything times 0 is 0: the terms $K_{fp}\\,0$ and $K_{pp}\\,0$ drop out")
        new1 = self.eqrow(["K_{ff}", "u_f", "=", "f_f"], [INK] * 4, Y1)
        row1 = self.morph(row1, new1, [(0, 0), (1, 1), (5, 2), (6, 3)], fade=(2, 3, 4), run_time=1.8)
        self.cue(row1, fast=True)
        self.wait(1.2)
        new2 = self.eqrow(["K_{pf}", "u_f", "=", "f_p", "+", "r_p"], [INK, INK, INK, INK, INK, GREEN], Y2)
        row2 = self.morph(row2, new2, [(0, 0), (1, 1), (5, 2), (6, 3), (7, 4), (8, 5)], fade=(2, 3, 4), run_time=1.8)
        self.cue(row2, fast=True)
        self.wait(1.5)
        new2 = self.eqrow(["r_p", "=", "K_{pf}", "u_f", "-", "f_p"], [GREEN, INK, INK, INK, INK, INK], Y2)
        row2 = self.morph(row2, new2, [(5, 0), (2, 1), (0, 2), (1, 3), (4, 4), (3, 5)], run_time=2.2, arc=-0.6)
        self.cue(row2, fast=True)
        self.note("row 2 is solved for the reactions; they follow once $u_f$ is known")
        self.wait(1.2)
        # only K_ff is needed for u_f
        dim = VGroup(*[sqm for (r, c), sqm in self.kcells.items() if NEWPOS[r] >= nf or NEWPOS[c] >= nf])
        self.play(dim.animate.set_opacity(0.2), self.blabs[1:4].animate.set_opacity(0.35), run_time=1.2)
        self.note(f"row 1 needs only $K_{{ff}}$: a ${nf}\\times{nf}$ symmetric positive definite system")
        self.wait(1.0)
        new1 = self.eqrow(["u_f", "=", "K_{ff}^{-1}", "f_f"], [BLUE, INK, INK, INK], Y1)
        row1 = self.morph(row1, new1, [(1, 0), (2, 1), (0, 2), (3, 3)], run_time=2.0, arc=0.6)
        self.cue(row1, fast=True)
        eqs = VGroup(row1, row2)
        self.grow_domain(eqs)
        self.wait(0.5)
        umax = float(np.abs(U).max())
        self.ucell = {d: Square(CS * 0.94, stroke_width=0, fill_opacity=1, fill_color=heat(U[d], umax)).move_to(vpos(UX, NEWPOS[d]))
                      for d in FDOFS}
        self.play(LaggedStart(*[FadeIn(c) for c in self.ucell.values()], lag_ratio=0.05), run_time=2.0)
        self.note(f"solved (TopOpt.jl's direct solver): $u_f$ fills the free part of $u$;  largest entry {umax:.2f}")
        self.wait(1.0)
        self.clear_note()
        self.rows, self.up0 = VGroup(row1, row2), up0
        self.deform()
        self.result()

    def grow_domain(self, eqs, k=1.25, cx=-3.35):
        """Enlarge the mesh and centre it, with the equations below it, in the left panel."""
        global SM_C, SM_S
        stage = VGroup(*[m for m in (self.body, self.gd_curve, self.hatch, self.gn_curve, self.p_arrows, self.bc_labels,
                                     self.polys, self.dots, self.nlab, self.elab, self.p_marks)])
        tgt = stage.copy().scale(k).move_to([cx, 0, 0])
        tgt.shift(UP * (2.6 - tgt.get_top()[1]))
        c_old, c_new = stage.get_center(), tgt.get_center()
        eq_t = eqs.copy().move_to([cx, 0, 0])
        eq_t.shift(UP * (tgt.get_bottom()[1] - 0.55 - eq_t.get_top()[1]))
        self.play(stage.animate.scale(k).move_to(c_new), eqs.animate.move_to(eq_t), run_time=1.8)
        SM_C = c_new + k * (SM_C - c_old)        # keep Psm() consistent with the moved mesh
        SM_S = k * SM_S

    def deform(self):
        self.step("8 · Each node moves by its two entries of u")
        sc = 0.12
        self.sc = sc
        Ux = U.reshape(-1, 2)
        free_nodes = sorted({d // 2 for d in FDOFS})
        self.play(FadeOut(self.elab), FadeOut(self.nlab), run_time=0.4)
        targets, sources = [], []
        for i in free_nodes:
            a, b = Psm(NODES[i]), Psm(NODES[i] + sc * Ux[i])
            targets.append(VGroup(Line(a, b, color=BLUE, stroke_width=3), Dot(b, radius=0.05, color=BLUE)))
            sources.append(VGroup(self.ucell[2 * i].copy(), self.ucell[2 * i + 1].copy()))
        self.note(f"node $n$ moves by $(u_{{2n-1}}, u_{{2n}})$, drawn at {sc} × the computed size")
        self.play(LaggedStart(*[ReplacementTransform(s, t) for s, t in zip(sources, targets)], lag_ratio=0.12), run_time=4.0)
        self.wait(1.5)
        ghost = VGroup(*[p.copy().set_fill(opacity=0).set_stroke(MUTED, 1.5, opacity=0.6) for p in self.polys])
        self.add(ghost)
        defo = VGroup(*[Polygon(*[Psm(NODES[n - 1] + sc * Ux[n - 1]) for n in e], color=BLUE, stroke_width=2.5,
                                fill_color=BLUE, fill_opacity=0.25) for e in ELEMS])
        new_dots = VGroup(*[Dot(Psm(NODES[i] + sc * Ux[i]), radius=0.06, color=INK) for i in range(NN)])
        self.play(*[Transform(p, q) for p, q in zip(self.polys, defo)], Transform(self.dots, new_dots),
                  *[FadeOut(t) for t in targets], run_time=2.5)
        self.ghost = ghost
        self.wait(1.5)
        self.clear_note()

    def result(self):
        # keep only the domain figure; move it to centre stage
        keep = [self.hdr, self._step, self.body, self.gd_curve, self.hatch, self.gn_curve, self.p_arrows, self.bc_labels,
                self.polys, self.dots, self.ghost, self.p_marks]
        keep_ids = {id(m) for k in keep for m in k.get_family()}
        others = [m for m in self.mobjects if id(m) not in keep_ids]
        self.play(*[FadeOut(m) for m in others], run_time=1.2)
        self.remove(*others)
        stage = VGroup(self.body, self.ghost, self.polys, self.gd_curve, self.hatch, self.gn_curve, self.p_arrows,
                       self.bc_labels, self.dots, self.p_marks)
        C2, S2 = np.array([0.3, -0.35, 0.0]), 1.75
        self.play(stage.animate.shift(-SM_C).scale(S2 / SM_S, about_point=ORIGIN).shift(C2), run_time=2.0)
        # the reaction arrow of the top clamped node comes in from the upper left: move the Γ_D label
        # to the right so the arrow and its label stay clear of it
        self.play(self.bc_labels[0].animate.shift(RIGHT * 1.1 + UP * 0.1), run_time=0.5)

        def Pst(x):
            return C2 + S2 * np.array([x[0], x[1], 0.0])

        self.step("9 · The result: deformed shape and support reactions")
        key = VGroup(T("grey: undeformed mesh", 17, MUTED),
                     T(f"blue: deformed mesh (displacements × {self.sc})", 17, BLUE)).arrange(RIGHT, buff=0.6).move_to([0.3, -2.75, 0])
        self.play(FadeIn(key), run_time=0.6)
        self.cue(key, hold=0.3)
        self.wait(2.5)
        pn = sorted({d // 2 + 1 for d in PDOFS})
        rr = R.reshape(-1, 2)
        rmax = float(np.abs(rr).max())
        rarr, rlab = VGroup(), VGroup()
        for k, n in enumerate(pn):
            a = Pst(NODES[n - 1])
            v = 1.1 * np.array([rr[k][0], rr[k][1], 0]) / rmax
            rarr.add(arrow(a - v, a - 0.08 * normalize(v), GREEN, 4, 0.16))      # the support pushes on the body
            lab = T(f"node {n}: r = ({rr[k][0]:+.2f}, {rr[k][1]:+.2f})", 16, GREEN).next_to(a - v, LEFT, buff=0.1)
            if v[1] < 0:                                      # arrow comes from above: keep clear of the Γ_D label
                lab.shift(DOWN * 0.2)
            rlab.add(lab)
        eq = TL(r"green: support reactions, $r_p=K_{pf}\,u_f-f_p$", 17, GREEN).move_to([0.3, -3.1, 0])
        self.play(LaggedStart(*[GrowArrow(r) for r in rarr], lag_ratio=0.3), FadeIn(eq), run_time=1.6)
        self.wait(1.0)
        self.play(FadeIn(rlab), run_time=0.8)
        self.cue(rlab, hold=0.4)
        self.wait(3.0)
        tot = R.reshape(-1, 2).sum(0)
        ftot = F.reshape(-1, 2).sum(0)
        self.note(f"check: the reactions sum to ({tot[0]:+.3f}, {tot[1]:+.3f}), exactly opposite to the applied load "
                  f"({ftot[0]:+.3f}, {ftot[1]:+.3f})", at=[0.3, -3.6, 0], size=17)
        self.wait(3.0)
        # credits
        self.wait(3.0)
