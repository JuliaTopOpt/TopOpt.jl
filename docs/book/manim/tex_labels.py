"""Turn the book's Pango-markup labels into LaTeX, so that mathematics in the
figures is typeset by TeX (Latin Modern math) instead of Unicode stand-ins.

``to_latex(markup)`` returns a LaTeX string for book_style.TL: plain words stay
in the text font (Noto Sans), and runs of mathematical tokens (variables,
sub/superscripts, Greek letters, operators and the numbers between them)
become one ``$...$`` span each. ``needs_math(s)`` says whether a label has any
mathematics at all; labels without it keep Manim's native Text.
"""

from __future__ import annotations

import html
import re

GREEK = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\varepsilon", "ϵ": r"\epsilon",
    "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta", "ϑ": r"\vartheta", "ι": r"\iota", "κ": r"\kappa",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi", "π": r"\pi", "ρ": r"\rho", "σ": r"\sigma",
    "τ": r"\tau", "υ": r"\upsilon", "φ": r"\varphi", "ϕ": r"\phi", "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega",
    "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda", "Ξ": r"\Xi", "Π": r"\Pi",
    "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
}
SYMBOLS = {
    "−": "-", "–": "-", "·": r"\cdot ", "⋅": r"\cdot ", "×": r"\times ", "½": r"{\tfrac12}", "¼": r"{\tfrac14}",
    "¾": r"{\tfrac34}", "⅓": r"{\tfrac13}", "′": "'", "″": "''", "ᵀ": r"^{\mathsf T}", "²": "^2", "³": "^3",
    "⁻¹": "^{-1}", "√": r"\sqrt", "∝": r"\propto ", "≠": r"\neq ", "≤": r"\le ", "≥": r"\ge ", "±": r"\pm ",
    "∓": r"\mp ", "∫": r"\int ", "∑": r"\sum ", "∇": r"\nabla ", "∂": r"\partial ", "∞": r"\infty ",
    "→": r"\to ", "←": r"\leftarrow ", "⇒": r"\Rightarrow ", "≈": r"\approx ", "∈": r"\in ", "∉": r"\notin ",
    "∪": r"\cup ", "∩": r"\cap ", "⊂": r"\subset ", "⊆": r"\subseteq ", "∅": r"\emptyset ", "…": r"\dots ",
    "⋯": r"\cdots ", "‖": r"\|", "⟨": r"\langle ", "⟩": r"\rangle ", "∘": r"\circ ", "⊗": r"\otimes ",
    "≡": r"\equiv ", "∼": r"\sim ", "~": r"\sim ", "⊥": r"\perp ", "⟂": r"\perp ", "⪰": r"\succeq ", "≻": r"\succ ", "÷": r"\div ", "ϱ": r"\varrho ", "𝒰": r"\mathcal{U}", "𝒫": r"\mathcal{P}", "𝒢": r"\mathcal{G}", "ᵏ": "^k", "ᵇ": "^b", "ᐟ": "'", "⊙": r"\odot ", "∀": r"\forall ", "ℝ": r"\mathbb{R}",
    "ℓ": r"\ell ", "ħ": r"\hbar ", "∖": r"\setminus ", "⌊": r"\lfloor ", "⌋": r"\rfloor ", "⌈": r"\lceil ",
    "⌉": r"\rceil ", "∗": "*", "°": r"^\circ", "ℂ": r"\mathbb{C}", "≪": r"\ll ", "≫": r"\gg ",
    "↦": r"\mapsto ", "∧": r"\wedge ", "∨": r"\vee ", "⁺": "^+", "⁻": "^-", "₀": "_0", "₁": "_1", "₂": "_2",
    "ᵢ": "_i", "ⱼ": "_j", "ₑ": "_e", "ₖ": "_k", "ₙ": "_n", "ᵖ": "^p", "ⁿ": "^n", "ᵗ": "^t", "≲": r"\lesssim ", "⟶": r"\longrightarrow ", "↔": r"\leftrightarrow ", "⇔": r"\Leftrightarrow ",
}
ACCENTS = {"\u0304": r"\bar", "\u0305": r"\bar", "\u0303": r"\tilde", "\u0302": r"\hat", "\u0307": r"\dot",
           "\u0308": r"\ddot", "\u20d7": r"\vec"}
FUNCS = {"sin", "cos", "tan", "tanh", "sinh", "cosh", "exp", "log", "ln", "det", "max", "min", "sup", "inf", "lim", "arg", "sgn",
         "tr", "diag", "argmin", "argmax", "span", "sech"}
UPRIGHT_SUB = {"min", "max", "ref", "tot", "eff", "new", "old", "mach", "vM", "crit", "cr", "VM", "init",
               "lin", "nl", "avg", "mean", "std", "opt", "true", "est", "exact", "rel", "abs", "solid",
               "void", "pen", "low", "up", "hi", "lo", "in", "out", "ext", "int", "vm", "VM", "lim", "adm", "MMA", "OC"}
MATH_CHARS = set(GREEK) | set(SYMBOLS) | set(ACCENTS) - {"–", "~", "…", "°", "∗"}
_TAG = re.compile(r"(<[^>]+>)")
_NUM = re.compile(r"^[−\-+]?(\d+([.,]\d+)?([eE][−\-+]?\d+)?|\.\d+|\d+/\d+)%?$")
_OPS = {"=", "+", "−", "-", "·", "×", "/", "<", ">", "≤", "≥", "≈", "≠", "∝", "→", ":", "∈", "±", "|", "*"}
_TEXT_ESC = {"\\": r"\textbackslash{}", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "{": r"\{",
             "}": r"\}", "\x10": r"\{", "\x11": r"\}", "$": r"\$", "^": r"\^{}", "~": r"\textasciitilde{}"}
_ENGLISH_SINGLE = {"a", "A", "I"}


def _decompose(s):
    import unicodedata
    out = []
    for ch in s:
        d = unicodedata.normalize("NFD", ch)
        out.append(d if len(d) == 2 and d[1] in ACCENTS else ch)
    return "".join(out)


def needs_math(s: str) -> bool:
    s = _decompose(s)
    return "<sub>" in s or "<sup>" in s or any(ch in MATH_CHARS for ch in s)


# symbols that stay in text runs are typeset as math: the text font lacks some (arrows)
_TEXT_AS_MATH = set(SYMBOLS) - {"–", "~", "…", "°", "∗", "·", "×", "½", "¼", "¾", "⅓", "′", "″", "−"}


_SYMBOL_FONT_CHARS = set("○●■□▲△★☆✓✗✔✘◆◇")  # not in Noto Sans


def _tex_text(s):
    def one(c):
        if c in _SYMBOL_FONT_CHARS:
            return r"{\fontspec{Noto Sans Symbols 2}" + c + "}"
        return _TEXT_ESC.get(c) or (f"${SYMBOLS[c].strip()}$" if c in _TEXT_AS_MATH else c)

    out = "".join(one(c) for c in s)
    return out.replace("\x07", "-").replace("\x0e", "–")


_SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁿⁱᵖᵗᵀᐟ", ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", "+", "n", "i", "p", "t", r"\mathsf{T}", "/"]))
_SUBS = dict(zip("₀₁₂₃₄₅₆₇₈₉ᵢⱼₑₖₙₚₓ₋₊", ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "i", "j", "e", "k", "n", "p", "x", "-", "+"]))


def _scripts(s):
    s = re.sub("[" + "".join(_SUP) + "]+", lambda m: "\x01^{" + "".join(_SUP[c] for c in m.group(0)) + "}\x02", s)
    return re.sub("[" + "".join(_SUBS) + "]+", lambda m: "\x01_{" + "".join(_SUBS[c] for c in m.group(0)) + "}\x02", s)


def _sqrt_groups(s):
    """√(…) → \\sqrt{…} with the matching parenthesis."""
    while "√(" in s:
        i = s.index("√(")
        depth, j = 0, i + 1
        while j < len(s):
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        if j >= len(s):
            break
        s = s[:i] + "\x08" + s[i + 2:j] + "\x09" + s[j + 1:]
    return s


def _math_atom(s):
    """Convert one math token (no spaces) to LaTeX."""
    s = _sqrt_groups(s)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if s.startswith("⁻¹", i) and not s.startswith("⁻¹ᐟ", i):
            out.append("^{-1}")
            i += 2
            continue
        if ch == "\x08":
            out.append(r"\sqrt{")
            i += 1
            continue
        if ch == "\x09":
            out.append("}")
            i += 1
            continue
        if i + 1 < len(s) and s[i + 1] in ACCENTS:
            j = i + 1
            inner = _math_atom(ch)
            while j < len(s) and s[j] in ACCENTS:
                inner = f"{ACCENTS[s[j]]}{{{inner}}}"
                j += 1
            out.append(inner)
            i = j
            continue
        if ch == "Σ" and (i + 1 == len(s) or s[i + 1] in "\x01 _"):
            out.append(r"\sum ")
        elif ch == "*" and i > 0 and s[i - 1] not in " (" and (i + 1 == len(s) or s[i + 1] in " ,;:)("):
            out.append("^{*}")
        elif ch in GREEK:
            out.append(GREEK[ch] + " ")
        elif ch in SYMBOLS:
            out.append(SYMBOLS[ch])
        elif ch in "{}\x10\x11":
            out.append({"\x10": r"\{", "\x11": r"\}"}.get(ch, "\\" + ch))
        elif ch in "%#&$":
            out.append("\\" + ch)
        else:
            out.append(ch)
        i += 1
    t = "".join(out)
    for f in sorted(FUNCS, key=len, reverse=True):
        t = re.sub(rf"(?<![\\A-Za-z]){f}(?![A-Za-z])", rf"\\operatorname{{{f}}}" if f in ("tr", "diag", "sgn", "argmin", "argmax", "span", "sech") else rf"\\{f}", t)
    # other named functions, comp(ρ), filter(x), stress(·): upright, not a product of italic letters
    t = re.sub(r"(?<![\\A-Za-z{])([A-Za-z]{3,})(?=\()", r"\\mathrm{\1}", t)
    return t


def _subsup(s):
    """Replace innermost <sub>/<sup> pairs by \\x00 markers holding LaTeX, until none are left."""
    pat = re.compile(r"<(sub|sup)>((?:(?!<su[bp]>).)*?)</\1>")
    while True:
        m = pat.search(s)
        if not m:
            return s
        kind, body = m.group(1), m.group(2)
        inner = body.replace("\x00", "")
        plain = re.sub(r"\x01[^\x02]*\x02", "", inner)
        if plain in UPRIGHT_SUB or (len(plain) > 2 and plain.isalpha() and plain.isascii()) or \
                (len(plain) >= 2 and plain.isupper() and plain.isascii() and plain.isalpha()):
            tex = rf"\mathrm{{{plain}}}"
        else:
            tex = _decode(inner, math=True)
        if kind == "sup" and plain == "T":
            tex = r"\mathsf{T}"
        tex = tex.replace(" ", "\x06")
        s = s[:m.start()] + "\x01" + ("_" if kind == "sub" else "^") + "{" + tex + "}" + "\x02" + s[m.end():]


def _decode(tok, math):
    """Expand \\x01...\\x02 sub/sup markers inside a token; other text is converted as math or text."""
    if math:
        tok = _sqrt_groups(tok)
    parts = re.split(r"(\x01[^\x02]*\x02)", tok)
    out = []
    for p in parts:
        if p.startswith("\x01"):
            out.append(p[1:-1])
        elif p:
            out.append(_math_atom(p) if math else _tex_text(p))
    return "".join(out)


_OP_CHARS = set("·×−→←⇒≈≤≥≠±∝∈∪∩⊂⊆=+<>/|")


def _is_mathy(word):
    core = word.strip(",.;:!?()[]\x10\x11")
    if not core or core in {"1D", "2D", "3D"}:  # dimensions are words
        return False
    if all(ch in _OP_CHARS for ch in core):  # a lone operator joins math, it does not start it
        return False
    if "\x01" in word or any(ch in MATH_CHARS for ch in word):
        return True
    if len(core) == 1 and core.isalpha() and core.isascii() and core not in _ENGLISH_SINGLE:
        return True
    if re.fullmatch(r"[A-Za-z]\([^ ]*\)", word.rstrip(",.;:!?")):  # f(x), u(ξ)
        return True
    if re.fullmatch(r"(%s)\(.*\)" % "|".join(FUNCS), core):  # log(c), exp(−x)
        return True
    if (core in FUNCS and core != "span") or re.fullmatch(r"[A-Za-z]\*", core):
        return True
    if re.match(r"^[A-Za-z]\*?\(", word.lstrip("([\x10")):  # L(x, … and x*(μ)
        return True
    if re.fullmatch(r"[\d.]*[A-Za-z](/[\dA-Za-z.]+)+", core) or re.fullmatch(r"\d+(\.\d+)?[A-Za-z]", core):
        return True  # h/2, 4b
    return False


def _jcore(word):
    """A word without its brackets and a sentence-final period: "0}." and "0.5." are numbers."""
    if re.fullmatch(r"\d+\.", word):  # a list number "3." starts prose
        return word
    return word.strip(",;:()[]\x10\x11").rstrip(".").strip(",;:()[]\x10\x11")


def _is_joiner(word):
    core = _jcore(word)
    if core and all(ch in _OP_CHARS for ch in core):
        return True
    return core in _OPS or bool(_NUM.match(core)) or bool(re.fullmatch(r"\d+/\d+", core)) or core in {"(", ")", "[", "]", "{", "}", "0", "1"} or \
        bool(re.fullmatch(r"[−\-+]?\d*[.,]?\d+([eE][−\-+]?\d+)?[,;]?", word))


_UNDERSCORE_SUB = re.compile(r"(?<![\w\\])([A-Za-z\u0391-\u03c9][′']?)_([A-Za-z0-9]{1,4})(?![\w_])")


def _chunk_to_latex(chunk):
    chunk = _UNDERSCORE_SUB.sub(r"\1<sub>\2</sub>", chunk)
    chunk = re.sub(r"(?<=[A-Za-z0-9)])\^\(([^()<>]*)\)", r"<sup>\1</sup>", chunk)  # A^(1/2)  # c_max, λ_cr, H′_b (not narrow_band_cells)
    s = _scripts(_subsup(chunk))
    s = s.replace("–", "\x0e")  # an en dash is punctuation (solid–void, Hashin–Shtrikman), never a minus
    s = re.sub(r"(?<=[^\sA-Za-z0-9])-(?=[A-Za-z]{3,})", "\x07", s)
    words = re.split(r"( +|\x07)", s)
    toks = [w for w in words]
    # indices of real words
    idx = [i for i, w in enumerate(toks) if w.strip() and w != "\x07"]
    kinds = {}
    for i in idx:
        kinds[i] = "m" if _is_mathy(toks[i]) else ("j" if _is_joiner(toks[i]) else "t")
    for k2, i in enumerate(idx):  # "I" or "a" next to an operator is a variable
        core = toks[i].strip(",.;:!?()[]")
        if core in _ENGLISH_SINGLE:
            prev = kinds.get(idx[k2 - 1]) if k2 > 0 else None
            nxt = toks[idx[k2 + 1]].strip() if k2 + 1 < len(idx) else ""
            if (k2 > 0 and toks[idx[k2 - 1]].strip() in _OPS) or nxt in _OPS:
                kinds[i] = "m"
    # a run: maximal sequence of m/j words containing at least one m, trimmed of j at the ends
    out = []
    k = 0
    n = len(idx)
    pos = 0
    while k < n:
        i = idx[k]
        if kinds[i] == "t":
            k += 1
            continue
        start = k
        depth = braces = 0
        while k < n and (kinds[idx[k]] != "t" or braces > 0):  # a set {t < φ < t + dt} stays one run
            if k > start and "  " in "".join(toks[idx[k - 1] + 1:idx[k]]):
                break  # two or more spaces separate quantities: "ρ = 0.5   c = 316"
            w = toks[idx[k]]
            depth += w.count("(") + w.count("[") - w.count(")") - w.count("]")
            braces += w.count("\x10") - w.count("\x11")
            k += 1
            if w.endswith((",", ";", ":")) and depth <= 0 and braces <= 0:
                break
        end = k  # exclusive
        if not any(kinds[idx[j]] == "m" for j in range(start, end)):
            continue
        a, b = start, end - 1
        while a <= b and kinds[idx[a]] == "j" and not _NUM.match(_jcore(toks[idx[a]])):
            a += 1
        while b >= a and kinds[idx[b]] == "j" and not _NUM.match(_jcore(toks[idx[b]])):
            b -= 1
        first = toks[idx[a]]
        if first.count(")") > first.count("("):  # "ρ)" closes a text parenthesis: keep it alone
            b = a
        while b > a:  # do not leave a parenthesis open inside the math
            span = "".join(toks[idx[a]:idx[b] + 1])
            if span.count("(") == span.count(")") and span.count("[") == span.count("]") and \
                    span.count("\x10") == span.count("\x11"):
                break
            b -= 1
        if a > b or not any(kinds[idx[j]] == "m" for j in range(a, b + 1)):
            continue
        out.append((idx[a], idx[b]))
    res = []
    last = 0
    for (i0, i1) in out:
        res.append(_tex_text_tokens(toks[last:i0]))
        span = "".join(toks[i0:i1 + 1])
        lead = re.match(r"^[(\[]*", span).group(0)
        trail = re.search(r"[,.;:!?]*$", span).group(0)
        core = span[len(lead):len(span) - len(trail)] if trail else span[len(lead):]
        # keep "(" inside when the run also closes it
        if lead and core.count(")") > core.count("("):
            core, lead = lead + core, ""
        while core.endswith(")") and core.count(")") > core.count("("):
            core, trail = core[:-1], ")" + trail
        if trail == ":" or trail:
            pass
        # "6.3e+10" inside math: write it as 6.3·10¹⁰ (LaTeX would read "e" as a variable)
        core = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)e([+\-−]?)0*(\d+)(?![\w.])",
                      lambda m: (m.group(1) + "·" if m.group(1) != "1" else "") + "10\x14"
                      + ("\x16" if m.group(2) and m.group(2) in "-−" else "") + m.group(3) + "\x15", core)
        core = re.sub(r"(?<=\d) +(?=[−\-+]?\d|\()", "\x0f", core)  # "[2 −1; −1 1]": keep the gap between numbers
        core = re.sub(r"(?<=[^\s=+\-−·×*/<>≤≥≈,;:(\[]) +(?=\()", "\x0f", core)  # "λ (log)", "10⁹ (c₀ = …)": keep the gap
        math = _decode(core, math=True).replace("\x0e", r"\text{–}").replace("\x0f", r"\ ").replace("\x14", "^{").replace("\x15", "}").replace("\x16", "-")
        res.append(_tex_text(lead) + "$" + math + "$" + _tex_text(trail))
        last = i1 + 1
    res.append(_tex_text_tokens(toks[last:]))
    return "".join(res)


def _tex_text_tokens(toks):
    def one(t):
        if len(t) >= 2 and not t.strip(" "):  # keep wide gaps: "ρ = 0.5   c = 316"
            return r"\quad " if len(t) >= 3 else r"\enspace "
        return _decode(t, math=False) if "\x01" in t else _tex_text(t)

    return "".join(one(t) for t in toks)


def to_latex(markup, is_markup=True):
    """LaTeX for a Pango-markup (or plain) label."""
    markup = _decompose(markup)
    if not is_markup:
        markup = html.escape(markup, quote=False)
    out = []
    stack = []
    for piece in _TAG.split(markup):
        if not piece:
            continue
        if piece.startswith("<") and piece.endswith(">") and not re.fullmatch(r"</?su[bp]>", piece):
            tag = piece[1:-1].strip()
            if tag.startswith("/"):
                if stack:
                    out.append(stack.pop())
                continue
            name = tag.split()[0].lower()
            if name == "b":
                out.append(r"\textbf{")
            elif name == "i":
                out.append(r"\textit{")
            elif name == "span":
                m = re.search(r"(?:foreground|color|fgcolor)\s*=\s*['\"]#?([0-9A-Fa-f]{6})['\"]", tag)
                w = re.search(r"weight\s*=\s*['\"](bold|heavy|700|800)['\"]", tag)
                pre = ""
                if m:
                    pre += rf"\textcolor[HTML]{{{m.group(1).upper()}}}{{"
                if w:
                    pre += r"\textbf{"
                out.append(pre or "{")
                stack.append("}" * ((1 if m else 0) + (1 if w else 0)) if pre else "}")
                continue
            elif name in ("small", "big", "tt", "u", "s"):
                out.append("{")
            else:
                out.append("{")
            stack.append("}")
            continue
        out.append(piece if "\\" in markup else piece.replace("{", "\x10").replace("}", "\x11"))  # a set {φ > 0}
    # now the string still holds <sub>/<sup> and text; tags became TeX groups. Convert text runs between
    # TeX group delimiters separately so that math never crosses a group boundary.
    s = "".join(out) + "".join(reversed(stack))
    s = html.unescape(s.replace("&lt;", "\x03").replace("&gt;", "\x04").replace("&amp;", "\x05"))
    pieces = re.split(r"(\\textbf\{|\\textit\{|\\textcolor\[HTML\]\{[0-9A-F]{6}\}\{|\{|\})", s)
    res = []
    for p in pieces:
        if re.fullmatch(r"\\textbf\{|\\textit\{|\\textcolor\[HTML\]\{[0-9A-F]{6}\}\{|\{|\}", p or "x"):
            res.append(p)
        elif p:
            res.append(_chunk_to_latex(p.replace("\x03", "<").replace("\x04", ">").replace("\x05", "&")))
    return "".join(res).replace("\x06", " ")
