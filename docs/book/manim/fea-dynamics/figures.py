"""Figures for the Time-Dependent Problems chapter (data: julia_out/, from dynamics_data.jl)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_style import *  # noqa: E402,F403

JOUT = Path(__file__).resolve().parent / "julia_out"
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def load(name):
    return json.loads((JOUT / name).read_text())


def poly(points, color, width=3.6, dashed=False):
    m = VMobject(color=color, stroke_width=width).set_points_as_corners([np.asarray(p) for p in points])
    return DashedVMobject(m, num_dashes=max(20, len(points) // 6)) if dashed else m


def tl_lines(lines, size=17, color=INK, buff=0.1):
    return VGroup(*[TL(s, size, color) for s in lines]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


def legend(rows, center):
    g = VGroup()
    for label, col, dashed in rows:
        line = DashedLine(ORIGIN, RIGHT * 0.45, color=col, stroke_width=4, dash_length=0.07) if dashed else \
            Line(ORIGIN, RIGHT * 0.45, color=col, stroke_width=4)
        g.add(VGroup(line, TL(label, 15, col)).arrange(RIGHT, buff=0.12))
    return g.arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(center)


def logticks(lo, hi):
    vals = list(range(lo, hi + 1))
    return vals, [("10" + str(v).translate(SUP)) if v not in (0, 1) else ("1" if v == 0 else "10") for v in vals]


class MethodOfLines(Scene):
    def construct(self):
        self.camera.background_color = BG
        b = load("beam.json")
        head = header("Space first, then time: the method of lines",
                      TL(r"The modes decouple the system; the fastest one decides whether a time step is stable", 20, MUTED))

        def box(x, title, lines, color, w=3.1):
            r = RoundedRectangle(width=w, height=2.0, corner_radius=0.16, fill_color=PANEL, fill_opacity=1,
                                 stroke_color=color, stroke_width=2.6).move_to([x, 1.05, 0])
            t = VGroup(TL(rf"\textbf{{{title}}}", 18, color), tl_lines(lines, 16)).arrange(DOWN, buff=0.14)
            if t.width > w - 0.3:
                t.scale_to_fit_width(w - 0.3)
            return VGroup(r, t.move_to(r))

        xs = [-5.35, -1.8, 1.8, 5.35]
        boxes = [
            box(xs[0], "PDE + weak form", [r"$\rho_m\ddot u-\nabla\cdot\sigma=b$", r"test with $v(x)$,", r"the same at every $t$"], INK),
            box(xs[1], "finite elements in space", [r"$u_h=\sum_j N_j(x)\,u_j(t)$", r"$M\ddot u+Ku=f(t)$", r"ODEs for nodal values"], BLUE),
            box(xs[2], "modes decouple", [r"$u=\sum_i q_i(t)\,\phi_i$", r"$\ddot q_i+\omega_i^2q_i=\phi_i^{\mathsf T}f$", r"one oscillator per mode"], TEAL),
            box(xs[3], "time stepping", [r"each mode sees $\Omega_i=\omega_i\Delta t$", r"stable only if stable", r"for $\omega_{\max}\Delta t$"], ORANGE),
        ]
        arrows = VGroup(*[arrow([xs[i] + 1.6, 1.05, 0], [xs[i + 1] - 1.6, 1.05, 0], color=AXIS, stroke_width=3.5)
                          for i in range(3)])
        # spectrum strip
        p = rounded_panel([0, -2.15], 13.6, 2.95)
        w = np.array(b["omega"])
        c2p, ax = make_plot_axes((-5.6, -2.75), 11.2, 0.9, (-2, 1), (0, 1), [-2, -1, 0, 1], [],
                                 xtick_labels=["10⁻²", "10⁻¹", "1", "10"], x_label=None, y_label=None)
        ticks = VGroup(*[Line(c2p(np.log10(x), 0.05), c2p(np.log10(x), 0.85), color=BLUE, stroke_width=1.2,
                              stroke_opacity=0.55) for x in w])
        lo = TL(rf"$\omega_1={w[0]:.4f}$", 16, BLUE).next_to(c2p(np.log10(w[0]), 0.85), UP, buff=0.08)
        hi = TL(rf"$\omega_{{\max}}={b['omega_max']:.2f}$", 16, ORANGE).next_to(c2p(np.log10(w[-1]), 0.85), UP, buff=0.08)
        title = TL(rf"the {len(w)} natural frequencies of a $40\times8$ cantilever (TopOpt.jl $K$, lumped $M$)", 16, MUTED
                   ).move_to([0, -0.98, 0])
        cr = TL(rf"explicit: $\Delta t\le 2/\omega_{{\max}}={b['dt_cr']:.3f}$, \quad period of mode 1: $T_1={b['T1']:.0f}$", 16, ORANGE
                ).move_to([0, -3.4, 0])
        self.add(head, *boxes, arrows, p, ax, ticks, lo, hi, title, cr)


class NewmarkSchemes(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = load("schemes.json")
        O = np.log10(np.array(d["Omega"]))
        head = header("The Newmark family on one mode, ü + ω²u = 0",
                      TL(r"Spectral radius and period error of one step against $\Omega=\omega\,\Delta t$", 20, MUTED))
        cols = {"central": ROSE, "linear": AMBER, "average": BLUE, "damped": TEAL}
        names = {"central": r"central difference, $(\beta,\gamma)=(0,\tfrac12)$", "linear": r"linear acceleration, $(\beta,\gamma)=(\tfrac16,\tfrac12)$",
                 "average": r"average acceleration, $(\beta,\gamma)=(\tfrac14,\tfrac12)$", "damped": r"damped, $(\beta,\gamma)=(0.3025,\,0.6)$"}
        left = rounded_panel([-3.55, -0.45], 6.8, 5.0)
        c2p, ax = make_plot_axes((-5.75, -2.2), 5.2, 3.55, (-1, 2), (0, 2.0), [-1, 0, 1, 2], [0, 0.5, 1, 1.5, 2],
                                 xtick_labels=["0.1", "1", "10", "100"], x_label=r"$\Omega=\omega\Delta t$",
                                 y_label=r"spectral radius $\rho$")
        g = VGroup()
        for k, col in cols.items():
            r = np.minimum(np.array(d[k]["rho"]), 2.0)
            g.add(poly([c2p(x, y) for x, y in zip(O, r)], col))
        g.add(DashedLine(c2p(-1, 1), c2p(2, 1), color=GRID, stroke_width=1.5))
        g.add(TL(r"$\Omega=2$", 14, ROSE).next_to(c2p(np.log10(2), 1.55), LEFT, buff=0.08))
        g.add(TL(r"$\Omega=2\sqrt3$", 14, AMBER).next_to(c2p(np.log10(2 * np.sqrt(3)), 1.35), RIGHT, buff=0.08))
        g.add(tl_lines([r"$\rho=1$ (no damping): average acceleration,",
                        r"and central / linear below their limits"], 13, MUTED).next_to(c2p(-0.92, 0.4), RIGHT, buff=0))
        right = rounded_panel([3.55, -0.45], 6.8, 5.0)
        d2p, ax2 = make_plot_axes((1.45, -2.2), 5.1, 3.55, (-1, 0.5), (0.9, 1.3), [-1, -0.5, 0, 0.5], [0.9, 1.0, 1.1, 1.2, 1.3],
                                  xtick_labels=["0.1", "0.32", "1", "3.2"], x_label=r"$\Omega=\omega\Delta t$",
                                  y_label=r"period ratio $\bar T/T$")
        g2 = VGroup()
        # average and damped acceleration agree to 0.3% here: draw average last, dashed, so both show
        for k in sorted(cols, key=lambda k: k == "average"):
            col = cols[k]
            pr = d[k]["period_ratio"]
            pts = [d2p(x, y) for x, y in zip(O, pr) if y is not None and x <= 0.5 and 0.9 <= y <= 1.3]
            if len(pts) > 2:
                g2.add(poly(pts, col, dashed=(k == "average")))
        g2.add(TL(r"average $\approx$ damped", 14, BLUE).next_to(d2p(0.12, 1.2), LEFT, buff=0.1))
        g2.add(DashedLine(d2p(np.log10(2 * np.pi / 20), 0.9), d2p(np.log10(2 * np.pi / 20), 1.3), color=GRID, stroke_width=1.5))
        g2.add(TL(r"20 steps per period", 14, MUTED).next_to(d2p(np.log10(2 * np.pi / 20), 1.27), RIGHT, buff=0.1))
        leg = legend([(names[k], cols[k], False) for k in cols], [0, 0, 0])
        leg = VGroup(*leg).arrange_in_grid(rows=2, cols=2, buff=(0.6, 0.1), col_alignments="ll").move_to([0, -3.45, 0])
        self.add(head, left, ax, g, right, ax2, g2, leg)


class HeatTheta(Scene):
    def construct(self):
        self.camera.background_color = BG
        h = load("heat.json")
        head = header("The θ-method on a cooling plate",
                      TL(rf"Forward Euler needs $\Delta t\le2/\lambda_{{\max}}={h['dt_cr']:.2e}$; Crank--Nicolson is stable but rings on modes it cannot resolve".replace("e-04", r"\cdot10^{-4}"), 20, MUTED))
        left = rounded_panel([-3.25, -0.6], 7.4, 5.5)
        tmax = 0.06
        c2p, ax = make_plot_axes((-5.95, -2.85), 5.6, 3.75, (0, tmax), (-0.5, 1.0), [0, 0.02, 0.04, 0.06], [-0.5, 0, 0.5, 1.0],
                                 x_label=r"time $t$", y_label=r"$T$ next to the wall")
        g = VGroup()

        def series(t, y, col, dashed=False, dots=False):
            pts = [c2p(a, np.clip(b, -0.5, 1.0)) for a, b in zip(t, y) if a <= tmax + 1e-12]
            out = VGroup(poly(pts, col, 3.2, dashed))
            if dots:
                out.add(*[Dot(p, radius=0.05, color=col) for p in pts])
            return out

        ex = h["exact"]
        g.add(series(ex["t"], ex["near"], INK, dashed=True))
        g.add(series(h["fe_below"]["t"], h["fe_below"]["near"], GREEN))
        fa_t, fa_y = h["fe_above"]["t"], h["fe_above"]["near"]
        g.add(series(fa_t, fa_y, ROSE))
        g.add(series(h["be_large"]["t"], h["be_large"]["near"], BLUE, dots=True))
        g.add(series(h["cn_large"]["t"], h["cn_large"]["near"], ORANGE, dots=True))
        leg = VGroup(legend([("exact (modal)", INK, True), (r"forward Euler, $0.95\,\Delta t_{\mathrm{cr}}$", GREEN, False),
                             (r"forward Euler, $1.05\,\Delta t_{\mathrm{cr}}$", ROSE, False)], ORIGIN),
                      legend([(r"backward Euler, $\Delta t=0.01$", BLUE, False),
                              (r"Crank--Nicolson, $\Delta t=0.01$", ORANGE, False)], ORIGIN)
                      ).arrange(RIGHT, buff=0.35, aligned_edge=UP).move_to([-3.25, 1.62, 0])
        right = rounded_panel([3.9, -0.6], 5.9, 5.5)
        p = h["profile"]
        x = np.array(h["profile_x"])
        d2p, ax2 = make_plot_axes((1.65, -2.85), 4.6, 4.0, (0, 1), (-0.5, 1.0), [0, 0.5, 1], [-0.5, 0, 0.5, 1.0],
                                  x_label=r"$x$ along $y=\tfrac12$", y_label=None)
        g2 = VGroup(DashedLine(d2p(0, 0), d2p(1, 0), color=GRID, stroke_width=1.5))
        for key, col, dashed in (("exact", INK, True), ("be", BLUE, False), ("cn", ORANGE, False)):
            xx = np.concatenate([[0], x, [1]])
            yy = np.concatenate([[0], p[key], [0]])
            g2.add(poly([d2p(a, b) for a, b in zip(xx, yy)], col, 3.2, dashed))
        t2 = TL(r"after one step of $\Delta t=0.01$", 16, MUTED).move_to([3.9, 1.85, 0])
        neg = TL(r"$T<0$: colder than anything in the problem", 15, ORANGE).move_to([3.95, -2.45, 0])
        self.add(head, left, ax, g, leg, right, ax2, g2, t2, neg)


class ExplicitImplicit(Scene):
    def construct(self):
        self.camera.background_color = BG
        b = load("beam.json")
        head = header("Explicit steps must resolve the fastest mode; implicit steps only the modes you want",
                      TL(rf"Step-loaded cantilever, TopOpt.jl $K$ and lumped $M$: $\Delta t_{{\mathrm{{cr}}}}=2/\omega_{{\max}}={b['dt_cr']:.3f}$, $T_1={b['T1']:.0f}$", 20, MUTED))
        s = abs(b["static_tip"])
        tend = 2.5 * b["T1"]

        def axes(cx, ylim=(-2.4, 0.4)):
            return make_plot_axes((cx - 2.05, -2.85), 3.6 if cx < -3 else 3.75, 3.9, (0, tend), ylim, [0, 300, 600], [-2, -1, 0],
                                  x_label=r"time $t$", y_label=r"tip $u_y/u_{\mathrm{static}}$" if cx < -3 else None,
                                  y_label_buff=0.62)

        P = [rounded_panel([x, -0.6], 4.55, 5.5) for x in (-4.6, 0.0, 4.6)]
        c1, a1 = axes(-3.95)
        mod = b["modal"]
        ref = [c1(t, y / s) for t, y in zip(mod["t"], mod["y"])]
        g1 = VGroup(poly(ref, INK, 5))
        cb = b["cd_below"]
        g1.add(poly([c1(t, y / s) for t, y in zip(cb["t"][::4], cb["y"][::4])], GREEN, 2.4, dashed=True))
        ca = b["cd_above"]
        pts = []
        for t, y in zip(ca["t"], ca["y"]):
            pts.append(c1(t, np.clip(y / s, -2.4, 0.4)))
        g1.add(poly(pts, ROSE, 2.4))
        t1 = tl_lines([r"central difference (black: modal solution)", rf"$0.98\,\Delta t_{{\mathrm{{cr}}}}$: on the black curve",
                       rf"$1.02\,\Delta t_{{\mathrm{{cr}}}}$: $\times1.5$ per step, 700 after 50 steps"], 14).move_to([-4.6, 1.6, 0])
        t1[2].set_color(ROSE)
        t1[1].set_color(GREEN)
        c2, a2 = axes(0.35)
        g2 = VGroup(poly([c2(t, y / s) for t, y in zip(mod["t"], mod["y"])], INK, 5))
        for key, col in (("nm_coarse", ORANGE), ("nm_fine", BLUE)):
            r = b[key]
            g2.add(poly([c2(t, y / s) for t, y in zip(r["t"], r["y"])], col, 2.6))
            g2.add(*[Dot(c2(t, y / s), radius=0.035, color=col) for t, y in zip(r["t"], r["y"])][:: 1 if key == "nm_coarse" else 3])
        t2 = tl_lines([r"average acceleration (black: modal solution)",
                       rf"20 steps per period: $\Delta t={b['nm_coarse']['dt_over_cr']:.0f}\,\Delta t_{{\mathrm{{cr}}}}$",
                       rf"80 steps per period: $\Delta t={b['nm_fine']['dt_over_cr']:.0f}\,\Delta t_{{\mathrm{{cr}}}}$"], 14).move_to([0.0, 1.6, 0])
        t2[1].set_color(ORANGE)
        t2[2].set_color(BLUE)
        crit = b["crit"]
        c3, a3 = make_plot_axes((2.85, -2.85), 3.65, 3.9, (0, 1.05), (0, 1.05), [0, 0.5, 1], [0, 0.5, 1],
                                x_label=r"element size $h$", y_label=None)
        g3 = VGroup()
        cs = np.sqrt(1 / (1 - 0.3 ** 2))
        g3.add(poly([c3(0, 0), c3(1.05, 1.05 / cs)], MUTED, 2.0, dashed=True))
        g3.add(*[Dot(c3(r["h"], r["dt_cr"]), radius=0.07, color=ORANGE) for r in crit])
        t3 = tl_lines([r"critical step $\Delta t_{\mathrm{cr}}$ (dots)", r"against $h/c$ (dashed)"], 14).move_to([4.6, 1.6, 0])
        for tb, cx in ((t1, -4.6), (t2, 0.0), (t3, 4.6)):   # text block at the panel top, inside the panel
            if tb.width > 4.15:
                tb.scale_to_fit_width(4.15)
            tb.move_to([cx, 1.95 - tb.height / 2, 0])
        self.add(head, *P, a1, g1, t1, a2, g2, t2, a3, g3, t3)


class NLDynamics(Scene):
    def construct(self):
        self.camera.background_color = BG
        n = load("nonlinear.json")
        head = header("Nonlinear dynamics: Newton iterations inside every time step",
                      TL(r"Average acceleration with the tangent $M/(\beta\Delta t^2)+K_T$, internal forces from TopOpt.jl's \texttt{NonlinearFEASolver}", 20, MUTED))
        P = [rounded_panel([x, -0.6], 4.55, 5.5) for x in (-4.6, 0.0, 4.6)]
        bb = n["beam"]
        tend = 2 * bb["T1"]
        c1, a1 = make_plot_axes((-5.95, -2.85), 3.35, 3.2, (0, tend), (-6.5, 0.5), [0, 300, 600], [-6, -4, -2, 0],
                                x_label=r"time $t$", y_label=r"tip deflection", y_label_buff=0.62)
        g1 = VGroup(poly([c1(t, y) for t, y in zip(bb["t"], bb["y_lin"])], MUTED, 3.0),
                    poly([c1(t, y) for t, y in zip(bb["t"], bb["y_nl"])], BLUE, 3.6),
                    DashedLine(c1(0, bb["static_nl"]), c1(tend, bb["static_nl"]), color=BLUE, stroke_width=1.6, dash_length=0.08),
                    DashedLine(c1(0, bb["static_lin"]), c1(tend, bb["static_lin"]), color=MUTED, stroke_width=1.6, dash_length=0.08))
        t1 = tl_lines([r"cantilever, step load at the tip", rf"nonlinear: swings to ${min(bb['y_nl']):.2f}$",
                       rf"linear: swings to ${min(bb['y_lin']):.2f}$", r"dashed: static deflections"], 14)
        t1[1].set_color(BLUE)
        t1[2].set_color(MUTED)
        tr = n["truss"]
        v = np.array(tr["v_path"])
        lam = np.array(tr["lambda_path"])
        h = tr["h"]
        c2, a2 = make_plot_axes((-1.35, -2.85), 3.35, 3.2, (0, 2.2 * h), (-1.0, 1.0), [0, h, 2 * h], [-1.0, -0.5, 0, 0.5, 1.0],
                                xtick_labels=["0", "h", "2h"], x_label=r"apex deflection $v$", y_label=r"load factor $\lambda$", y_label_buff=0.72)
        ld = tr["lambda_dyn"]
        U = np.concatenate([[0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(v))])
        vstar = v[1:][np.argmax(U[1:] / v[1:])]
        mask = v <= vstar
        area = Polygon(*[c2(a, b) for a, b in zip(v[mask], lam[mask])], c2(vstar, 0), c2(0, 0),
                       fill_color=BLUE, fill_opacity=0.18, stroke_width=0)
        rect = Rectangle(width=c2(vstar, 0)[0] - c2(0, 0)[0], height=c2(0, ld)[1] - c2(0, 0)[1],
                         stroke_color=ORANGE, stroke_width=2.4, fill_opacity=0).move_to((c2(0, 0) + c2(vstar, ld)) / 2)
        g2 = VGroup(area, rect, poly([c2(a, b) for a, b in zip(v, lam) if a <= 2.2 * h and -1.0 <= b <= 1.0], INK, 3.4),
                    DashedLine(c2(0, tr["lambda_lim"]), c2(2.2 * h, tr["lambda_lim"]), color=MUTED, stroke_width=1.6, dash_length=0.08),
                    DashedLine(c2(0, ld), c2(2.2 * h, ld), color=ORANGE, stroke_width=1.6, dash_length=0.08))
        t2 = tl_lines([r"two-bar truss, static path", rf"static limit: $\lambda_{{\lim}}={tr['lambda_lim']:.3f}$",
                       rf"sudden load snaps at $\lambda_{{\mathrm{{dyn}}}}={ld:.3f}$", r"shaded area $=$ rectangle", r"(work of the load $=$ barrier)"], 14)
        t2[2].set_color(ORANGE)
        c3, a3 = make_plot_axes((3.25, -2.85), 3.35, 3.2, (0, 3 * tr["T0"]), (0, 3 * h), [0, 20, 40], [0, h, 2 * h, 3 * h],
                                ytick_labels=["0", "h", "2h", "3h"], x_label=r"time $t$", y_label=r"apex deflection $v$", y_label_buff=0.62)
        g3 = VGroup(DashedLine(c3(0, h), c3(3 * tr["T0"], h), color=GRID, stroke_width=1.5))
        for key, col in (("below", BLUE), ("above", ORANGE)):
            r = tr["runs"][key]
            g3.add(poly([c3(t, y) for t, y in zip(r["t"], r["v"])], col, 3.0))
        t3 = tl_lines([r"apex deflection after a sudden load", rf"$0.95\,\lambda_{{\mathrm{{dyn}}}}$: stays near the top",
                       rf"$1.05\,\lambda_{{\mathrm{{dyn}}}}$: snaps through and back"], 14)
        t3[1].set_color(BLUE)
        t3[2].set_color(ORANGE)
        for tb, cx in ((t1, -4.6), (t2, 0.0), (t3, 4.6)):   # text block at the panel top, inside the panel
            if tb.width > 4.15:
                tb.scale_to_fit_width(4.15)
            tb.move_to([cx, 1.95 - tb.height / 2, 0])
        self.add(head, *P, a1, g1, t1, a2, g2, t2, a3, g3, t3)


class SnapThrough(Scene):
    """Animation: the two-bar truss under a suddenly applied load just below and just above λ_dyn."""

    def construct(self):
        self.camera.background_color = BG
        tr = load("nonlinear.json")["truss"]
        h, a = tr["h"], 1.0
        head = header("A sudden load snaps the arch through below its static limit",
                      TL(rf"Two-bar truss, apex mass $m=1$; static limit $\lambda_{{\lim}}={tr['lambda_lim']:.3f}$, dynamic threshold $\lambda_{{\mathrm{{dyn}}}}={tr['lambda_dyn']:.3f}$", 20, MUTED))
        runs = [("below", BLUE, -3.55, r"$\lambda=0.95\,\lambda_{\mathrm{dyn}}$: bounces back"),
                ("above", ORANGE, 3.55, r"$\lambda=1.05\,\lambda_{\mathrm{dyn}}$: snaps through")]
        s = 2.4
        geo = {}
        trk = {key: ValueTracker(0.0) for key, *_ in runs}  # one clock per panel: they play one after the other
        self.add(head)
        for key, col, cx, label in runs:
            t = trk[key]
            r = tr["runs"][key]
            ts, vs = np.array(r["t"]), np.array(r["v"])
            panel = rounded_panel([cx, -0.68], 6.8, 5.86)
            base = np.array([cx, 0.1, 0])

            def P(x, y, base=base):
                return base + s * np.array([x, y, 0])

            supports = VGroup(*[Triangle(color=INK, fill_color=GRID, fill_opacity=1, stroke_width=2).scale(0.16)
                                .move_to(P(x, 0) + np.array([0, -0.15, 0])) for x in (-a, a)])
            ghost = VGroup(DashedLine(P(-a, 0), P(0, h), color=GRID, stroke_width=2),
                           DashedLine(P(a, 0), P(0, h), color=GRID, stroke_width=2))
            flat = DashedLine(P(-a - 0.1, 0), P(a + 0.1, 0), color=GRID, stroke_width=1.2, dash_length=0.06)

            def bars(ts=ts, vs=vs, P=P, col=col, t=t):
                v = float(np.interp(t.get_value(), ts, vs))
                apex = P(0, h - v)
                g = VGroup(Line(P(-a, 0), apex, color=col, stroke_width=7), Line(P(a, 0), apex, color=col, stroke_width=7),
                           Dot(apex, radius=0.12, color=INK))
                g.add(Arrow(apex + np.array([0, 0.75, 0]), apex + np.array([0, 0.12, 0]), buff=0, color=ROSE,
                            stroke_width=5, max_tip_length_to_length_ratio=0.3))
                return g

            # trace of v(t)
            c2p, ax = make_plot_axes((cx - 2.8, -3.0), 5.6, 1.25, (0, ts[-1]), (0, 3 * h), [0, 20, 40], [0, h, 2 * h, 3 * h],
                                     ytick_labels=["0", "h", "2h", "3h"], tick_font=12, x_label="time t", y_label=None,
                                     label_font=14, x_label_buff=0.42)

            def trace(ts=ts, vs=vs, c2p=c2p, col=col, t=t):
                m = ts <= t.get_value() + 1e-9
                pts = [c2p(a_, b_) for a_, b_ in zip(ts[m], vs[m])]
                if len(pts) < 2:
                    pts = [c2p(0, 0), c2p(0, 0)]
                return VMobject(color=col, stroke_width=3).set_points_as_corners(pts)

            hline = DashedLine(c2p(0, h), c2p(ts[-1], h), color=GRID, stroke_width=1.2, dash_length=0.06)
            lab = TL(label, 18, col).move_to([cx, 1.75, 0])
            vl = TL(r"apex deflection $v(t)$; dashed: $v=h$, the flat position", 13, MUTED).move_to([cx, -1.48, 0])
            self.add(panel, supports, ghost, flat, ax, hline, lab, vl, always_redraw(bars), always_redraw(trace))
            geo[key] = (P, c2p, ts, vs, col)
        tend = min(tr["runs"]["below"]["t"][-1], tr["runs"]["above"]["t"][-1])
        self.wait(0.6)
        for key, *_ in runs:
            self.play(trk[key].animate.set_value(tend), run_time=8, rate_func=linear)
            self.wait(1.0)
        # mark the deepest point of the snap, so the final frame (the poster) shows the inverted arch
        P, c2p, ts, vs, col = geo["above"]
        i = int(np.argmax(vs))
        apex = P(0, h - vs[i])
        snap = VGroup(DashedLine(P(-a, 0), apex, color=col, stroke_width=3), DashedLine(P(a, 0), apex, color=col, stroke_width=3),
                      Dot(apex, radius=0.08, color=col), Dot(c2p(ts[i], vs[i]), radius=0.07, color=col))
        snap.add(VGroup(T("deepest point:", 15, col), TL(rf"$v={vs[i] / h:.1f}h$ (inverted)", 15, col))
                 .arrange(DOWN, buff=0.05).move_to(apex + UP * 0.85))
        self.play(FadeIn(snap), run_time=0.8)
        self.wait(1.5, frozen_frame=False)
