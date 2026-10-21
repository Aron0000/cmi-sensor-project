# -*- coding: utf-8 -*-
"""
LaTeX -> HTML preview renderer for paper/main.tex (KaTeX edition).

The machine has no TeX distribution, so this renders a faithful
approximation of the ICLR layout (letter, 1.5in side margins, 5.5in x 9in
text area, Times 10pt) into HTML.  Math is rendered by KaTeX (real LaTeX
syntax, no placeholders); citations are numbered [n]; the bibliography is
a single numbered reference list; there is no appendix in this version.

Run:  ./.venv/Scripts/python.exe paper/tex2preview.py
"""
import re
from pathlib import Path

ROOT = Path("E:/cmi-detect/paper")
TEX = ROOT / "main.tex"
BIB = ROOT / "refs.bib"
OUT = ROOT / "preview.html"

TEXTW = 5.5  # inches

# ---- bibliography -------------------------------------------------------
# ICLR citations are author-year (natbib).  Only cited entries appear in the
# reference list, exactly as BibTeX would produce them.
_bib = re.sub(r"(?m)^\s*%.*$", "", BIB.read_text(encoding="utf-8"))


_ACCENT = {"'": {"e": "é", "a": "á", "i": "í", "o": "ó", "u": "ú",
                 "c": "ć", "n": "ń", "s": "ś", "y": "ý"},
           "`": {"e": "è", "a": "à", "i": "ì", "o": "ò", "u": "ù"},
           "^": {"e": "ê", "a": "â", "i": "î", "o": "ô", "u": "û"},
           '"': {"e": "ë", "a": "ä", "i": "ï", "o": "ö", "u": "ü"},
           "~": {"n": "ñ", "a": "ã", "o": "õ"},
           "c": {"c": "ç"}}


def _accent(s):
    return re.sub(r"\\(['`^\"~c])\{?([a-zA-Z])\}?",
                  lambda m: _ACCENT.get(m.group(1)[0], {}).get(
                      m.group(2), m.group(2)),
                  s)


def _bib_entries(txt):
    ents = {}
    for m in re.finditer(r"@\w+\{(\w+),\s*(.*?)\n\}\s*\n", txt + "\n\n", re.S):
        key, fields = m.group(1), m.group(2)
        f = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*(?:\n|$)",
                            fields, re.S))
        ents[key] = {k: _accent(re.sub(r"[{}]", "", v)) for k, v in f.items()}
    return ents


BIBENT = _bib_entries(_bib)


def _name_parts(n):
    n = n.strip()
    if "," in n:
        last, given = n.split(",", 1)
    else:
        w = n.split()
        last, given = (w[-1], " ".join(w[:-1])) if w else (n, "")
    init = " ".join(t[0] + "." for t in given.split() if t)
    return last.strip(), last.strip() + (", " + init if init else "")


def _authors(field):
    return [_name_parts(x) for x in field.split(" and ") if x.strip()]


def _bib_authors(key):
    """plainnat author string: 'Kuhn, H. W. and Munkres, J.'"""
    s = [x[1] for x in _authors(BIBENT.get(key, {}).get("author", ""))]
    if not s:
        return ""
    if len(s) == 1:
        return s[0]
    if len(s) == 2:
        return s[0] + " and " + s[1]
    return ", ".join(s[:-1]) + ", and " + s[-1]


def _cite_label(key):
    """natbib in-text label: 'Kuhn' / 'Kuhn and Munkres' / 'Kuhn et al.'"""
    a = _authors(BIBENT.get(key, {}).get("author", ""))
    if not a:
        return key
    if len(a) == 1:
        return a[0][0]
    if len(a) == 2:
        return a[0][0] + " and " + a[1][0]
    return a[0][0] + " et al."


CITED = []          # citation keys in order of first use (BibTeX-like)


def _ref_sort_key(k):
    a = _authors(BIBENT.get(k, {}).get("author", ""))
    return ((a[0][0] if a else k).lower(),
            BIBENT.get(k, {}).get("year", ""), k)

MATH_MACROS = [
    (r"\hfone", r"\mathrm{H\text{-}F1}"),
    (r"\qvec", r"\mathbf{q}"),
    (r"\logP", r"\log P"),
]
TEXT_MACROS = [
    (r"\hfone", "H-F1"),
    (r"\qvec", "<b>q</b>"),
    (r"\logP", "log&#8202;P"),
    (r"\mathcal{S}", "<i>S</i>"),
    (r"\mathbb{Z}", "<b>Z</b>"),
    (r"\mathbb{R}", "<b>R</b>"),
    (r"\arg\max", "argmax"),
    (r"\mathrm{", ""), (r"\text{", ""),
    (r"\pm", "±"), (r"\times", "×"), (r"\cdot", "·"),
    (r"\mu", "μ"), (r"\le", "≤"), (r"\ge", "≥"), (r"\to", "→"),
    (r"\leftarrow", "←"), (r"\in", "∈"), (r"\sum", "∑"),
    (r"\ldots", "…"), (r"\Delta", "Δ"), (r"\max", "max"),
    (r"\forall", "∀"), (r"\approx", "≈"), (r"\{", "{"), (r"\}", "}"),
    (r"\,", "&#8202;"), (r"\;", "&#8194;"), (r"\!", ""),
    (r"\_", "_"), (r"\%", "%"), (r"\&", "&amp;"),
    (r"---", "—"), (r"--", "–"),
    (r"~", " "), (r"\@", "@"), (r"\.", "."),
]


def grab_braced(s, i):
    assert s[i] == "{", s[i:i + 20]
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def expand_macros(t, macros):
    for a, b in macros:
        t = t.replace(a, b)
    return t


def sub_footnotes(t):
    """\\footnote{...} -> inline superscript note (preview only)."""
    out = []
    i = 0
    while i < len(t):
        k = t.find(r"\footnote{", i)
        if k == -1:
            out.append(t[i:])
            break
        out.append(t[i:k])
        inner, j = grab_braced(t, k + len(r"\footnote"))
        inner = re.sub(r"\\url\{([^}]*)\}", r"\1", inner)
        inner = clean_text(inner)
        out.append(f' <sup class="fn">[{inner}]</sup> ')
        i = j
    return "".join(out)


def sub_cites(t):
    """\\citep{k1,k2} -> (Kuhn, 1955; Cuturi, 2013)   [author-year, ICLR]
       \\citet{k}     -> Kuhn (1955)"""
    def rep(m):
        kind = m.group(1) or "p"
        keys = [k.strip() for k in m.group(2).split(",") if k.strip()]
        for k in keys:
            if k not in CITED:
                CITED.append(k)
        if kind == "t":
            return "; ".join(
                f'<a class="cite" href="#ref-{k}">{_cite_label(k)} '
                f'({BIBENT.get(k,{}).get("year","")})</a>' for k in keys)
        body = "; ".join(
            f'<a class="cite" href="#ref-{k}">{_cite_label(k)}, '
            f'{BIBENT.get(k,{}).get("year","")}</a>' for k in keys)
        return "(" + body + ")"
    return re.sub(r"\\cite(t|p|alp|alt)?\{([^}]*)\}", rep, t)


def clean_text(t):
    """Clean a non-math LaTeX fragment to HTML."""
    out = expand_macros(t, TEXT_MACROS)
    out = re.sub(r"\\[#%_&]", lambda m: m.group(0)[1], out)
    out = re.sub(r"\\[,;:!]", " ", out)
    out = re.sub(r"\\(?=\s)", " ", out)   # escaped space: '\ '
    out = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", out)
    out = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"<i>\1</i>", out)
    out = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", out)
    out = re.sub(r"\\texttt\{([^{}]*)\}", r"<code>\1</code>", out)
    out = re.sub(r"\\textsc\{([^{}]*)\}",
                 r"<span style='font-variant:small-caps'>\1</span>", out)
    out = re.sub(r"\\label\{[^}]*\}", "", out)
    out = re.sub(r"\\eqref\{([^}]*)\}",
                 lambda m: "(" + REFS.get(m.group(1), "REF") + ")", out)
    out = re.sub(r"\\ref\{([^}]*)\}", lambda m: REFS.get(m.group(1), "REF"), out)
    out = re.sub(r"\\url\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\[a-zA-Z]+", "", out)
    out = out.replace("$", "")
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def clean_mixed(t):
    """Clean text but keep $...$ math raw (for KaTeX)."""
    t = sub_footnotes(t)
    t = sub_cites(t)
    parts = re.split(r"(\$[^$]+\$)", t)
    res = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 2:
            res.append(expand_macros(p, MATH_MACROS))
        else:
            pre = " " if p[:1] in " \n\t" else ""
            post = " " if p[-1:] in " \n\t" else ""
            res.append(pre + clean_text(p) + post)
    return "".join(res)


# ---------------------------------------------------------------- parse
src = TEX.read_text(encoding="utf-8")
src = re.sub(r"(?m)^%.*$", "", src)
body = src.split("\n\\begin{document}", 1)[1]
body = body.split(r"\end{document}", 1)[0]

# --- resolve \ref labels: pre-pass assigning figure/table/alg/section
# numbers in document order (same counters as the main loop) -----------
REFS = {}
_sec = _fig = _tab = _alg = _eq = 0
_sub = 0         # subsection counter within the current section
_app = 0          # 0 = main matter, else index of appendix section (A=1, B=2...)
_first_app_sec = False
_j = 0
_ax = body.find(r"\appendix")
_lab = lambda blk, kind: re.search(r"\\label\{([^}]*)\}", blk)
while _j < len(body):
    m = re.compile(r"\\begin\{(figure|table|algorithm|equation)\}|\\section\{|"
                   r"\\subsection\{|\\label\{((?:sec|app):[^}]*)\}").search(body, _j)
    if not m:
        break
    tok = m.group(0)
    if _ax != -1 and m.start() > _ax and _app == 0:
        # entering the appendix: floats restart and are prefixed with A
        _app = 1
        _fig = _tab = 0
    if tok.startswith(r"\begin{figure"):
        e = body.index(r"\end{figure}", _j)
        blk = body[m.start():e]
        _fig += 1
        lm = _lab(blk, "fig")
        if lm:
            REFS[lm.group(1)] = ("A" if _app else "") + str(_fig)
        _j = e + 12
    elif tok.startswith(r"\begin{table"):
        e = body.index(r"\end{table}", _j)
        blk = body[m.start():e]
        _tab += 1
        lm = _lab(blk, "tab")
        if lm:
            REFS[lm.group(1)] = ("A" if _app else "") + str(_tab)
        _j = e + 11
    elif tok.startswith(r"\begin{algorithm"):
        e = body.index(r"\end{algorithm}", _j)
        blk = body[m.start():e]
        _alg += 1
        lm = _lab(blk, "alg")
        if lm:
            REFS[lm.group(1)] = str(_alg)
        _j = e + 15
    elif tok.startswith(r"\begin{equation"):
        e = body.index(r"\end{equation}", _j)
        blk = body[m.start():e]
        _eq += 1
        lm = _lab(blk, "eq")
        if lm:
            REFS[lm.group(1)] = str(_eq)
        _j = e + 14
    elif tok.startswith(r"\section{"):
        if _app:
            if _first_app_sec:      # the first appendix section is already "A"
                _app += 1
            _first_app_sec = True
        else:
            _sec += 1
        _sub = 0
        _j = m.end()
    elif tok.startswith(r"\subsection{"):
        if not _app:
            _sub += 1
        _j = m.end()
    else:
        if _app:
            REFS[m.group(2)] = chr(ord("A") + _app - 1)
        else:
            REFS[m.group(2)] = f"{_sec}.{_sub}" if _sub else str(_sec)
        _j = m.end()

title, _ = grab_braced(src[src.index(r"\title") + 6:], 0)

parts = []
sec = sub_n = fig = tab = alg = 0
in_app = False      # after \appendix: sections A, B ... floats A-1, A-2 ...
app_sec = 0
i = 0

while i < len(body):
    if body.startswith(r"\appendix", i):
        in_app = True
        app_sec = 0
        fig = tab = 0
        i += len(r"\appendix")
        continue
    if body.startswith(r"\maketitle", i):
        parts.append(
            f'<div class="title">{clean_text(title)}</div>'
            '<div class="author">LI Huanrong</div>'
            '<div class="affil">City University of Hong Kong, '
            'Hong Kong SAR, China</div>')
        i += len(r"\maketitle")
        continue
    if body.startswith(r"\begin{abstract}", i):
        j = body.index(r"\end{abstract}", i)
        inner = body[i + len(r"\begin{abstract}"):j]
        parts.append('<div class="abstract"><span class="abslabel">Abstract</span>'
                     + clean_mixed(inner) + "</div>")
        i = j + len(r"\end{abstract}")
        continue
    if body.startswith(r"\section", i):
        k = i + 8
        if body[k:k + 1] == "*":        # \section*{...} -- unnumbered
            k += 1
            lab, i = grab_braced(body, k)
            parts.append(f"<h2>{clean_text(lab)}</h2>")
            continue
        lab, i = grab_braced(body, k)
        # ICLR / article default: figures and tables are numbered
        # continuously through the main text; the appendix restarts at A1.
        if in_app:
            app_sec += 1
            head = chr(ord("A") + app_sec - 1)
        else:
            sec += 1
            head = str(sec)
        sub_n = 0
        parts.append(f"<h2>{head}. {clean_text(lab)}</h2>" if in_app
                     else f"<h2>{head}. {clean_text(lab)}</h2>")
        continue
    if body.startswith(r"\subsection", i):
        lab, i = grab_braced(body, i + 11)
        sub_n += 1
        if in_app:
            head = f"{chr(ord('A') + app_sec - 1)}.{sub_n}"
        else:
            head = f"{sec}.{sub_n}"
        parts.append(f"<h3>{head} {clean_text(lab)}</h3>")
        continue
    if body.startswith(r"\paragraph", i):
        lab, i = grab_braced(body, i + 10)
        lab = lab.strip().rstrip(".").strip()
        parts.append(f'<p class="par"><b>{clean_text(lab)}.</b> ')
        parts.append("PARA_OPEN")
        continue
    if body.startswith((r"\begin{enumerate}", r"\begin{itemize}"), i):
        env = "enumerate" if body.startswith(r"\begin{enumerate}", i) \
            else "itemize"
        j = body.index(r"\end{%s}" % env, i)
        blk = body[i + len(r"\begin{%s}" % env):j]
        items, k = [], 0
        while True:
            m = re.search(r"\\item\b", blk[k:])
            if not m:
                break
            start = k + m.end()
            nxt = blk.find(r"\item", start)
            item = blk[start:nxt if nxt != -1 else len(blk)]
            items.append("<li>" + clean_mixed(item) + "</li>")
            k = start if nxt == -1 else nxt
        tag = "ol" if env == "enumerate" else "ul"
        parts.append(f'<{tag} class="elist">' + "".join(items) + f"</{tag}>")
        i = j + len(r"\end{%s}" % env)
        continue
    if body.startswith(r"\begin{figure}", i):
        j = body.index(r"\end{figure}", i)
        blk = body[i:j]
        m = re.search(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]*)\}", blk)
        opts, path = m.group(1) or "", m.group(2)
        w = TEXTW
        mm = re.search(r"width=([\d.]+)\\linewidth", opts)
        if mm:
            w = TEXTW * float(mm.group(1))
        cap, _ = grab_braced(blk, blk.index(r"\caption") + 8)
        fig += 1
        parts.append(
            f'<div class="float fig"><img src="{path.replace(".pdf", ".png")}" '
            f'style="width:{w:.3f}in"><div class="cap"><b>Figure '
            f'{"A" if in_app else ""}{fig}</b> '
            f'{clean_mixed(cap)}</div></div>')
        i = j + len(r"\end{figure}")
        continue
    if body.startswith(r"\begin{table}", i):
        j = body.index(r"\end{table}", i)
        blk = body[i:j]
        cap, _ = grab_braced(blk, blk.index(r"\caption") + 8)
        m = re.search(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}",
                      blk, re.S)
        colspec, rows_txt = m.group(1), m.group(2)
        ncol = len([c for c in colspec if c in "lcrp"])
        rows = []
        for raw in rows_txt.split(r"\\"):
            raw = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", raw)
            if not raw.strip():
                continue
            cells = [c.strip() for c in raw.split("&")]
            if any(cells):
                rows.append(cells)
        tab += 1
        th = "".join(f"<th>{clean_mixed(c)}</th>" for c in rows[0])
        tr = ""
        for r in rows[1:]:
            r = r + [""] * (ncol - len(r))
            tr += "<tr>" + "".join(f"<td>{clean_mixed(c)}</td>" for c in r) + "</tr>"
        parts.append(
            f'<div class="float tab"><div class="cap"><b>Table '
            f'{"A" if in_app else ""}{tab}</b> '
            f'{clean_mixed(cap)}</div><table><thead><tr>{th}</tr></thead>'
            f"<tbody>{tr}</tbody></table></div>")
        i = j + len(r"\end{table}")
        continue
    if body.startswith(r"\begin{equation}", i):
        j = body.index(r"\end{equation}", i)
        inner = body[i + len(r"\begin{equation}"):j]
        inner = re.sub(r"\\label\{[^}]*\}", "", inner)
        inner = expand_macros(inner, MATH_MACROS)
        parts.append(f'<div class="eq">$${inner.strip()}$$</div>')
        i = j + len(r"\end{equation}")
        continue
    if body.startswith(r"\begin{algorithm}", i):
        j = body.index(r"\end{algorithm}", i)
        blk = body[i:j]
        cap, _ = grab_braced(blk, blk.index(r"\caption") + 8)
        lines = []
        for ln in blk.splitlines():
            ln = ln.strip()
            if ln.startswith(("\\begin", "\\end", "\\caption", "\\label")):
                continue
            if not ln or ln.startswith("\\KwIn") or ln.startswith("\\KwOut"):
                lines.append(ln)
                continue
            lines.append(ln.rstrip("\\;").replace(";", ""))
        alg += 1
        code = "<br>".join(clean_text(l) for l in lines)
        parts.append(
            f'<div class="float alg"><div class="cap"><b>Algorithm {alg}</b> '
            f'{clean_text(cap)}</div><div class="algbody">{code}</div></div>')
        i = j + len(r"\end{algorithm}")
        continue
    if body.startswith(r"\bibliographystyle", i):
        i = body.index("\n", i)
        continue
    if body.startswith(r"\bibliography", i):
        lis = []
        for key in sorted(CITED, key=_ref_sort_key):
            f = BIBENT.get(key, {})
            venue = (f.get("booktitle") or f.get("journal")
                     or f.get("institution", ""))
            li = f"{_bib_authors(key)} ({f.get('year','')}). {f.get('title','')}."
            if venue:
                li += f" <i>{venue}</i>"
            if f.get("volume"):
                li += f", {f['volume']}"
                if f.get("number"):
                    li += f"({f['number']})"
            if f.get("pages"):
                li += f", {f['pages'].replace('--', '-')}"
            li += "."
            lis.append(f'<li id="ref-{key}">{li}</li>')
        parts.append('<h2>References</h2><ul class="refs">'
                     + "".join(lis) + "</ul>")
        i = body.index("}", i) + 1
        continue
    if body.startswith(r"\vspace{", i):
        i = body.index("}", i) + 1
        continue
    if body.startswith(r"\addcontentsline", i):
        k = i
        for _ in range(3):               # {toc}{section}{Name}
            k = body.index("{", k) + 1
            d = 1
            while d:
                if body[k] == "{":
                    d += 1
                elif body[k] == "}":
                    d -= 1
                k += 1
        i = k
        continue
    if body.startswith(r"\renewcommand", i) or \
            body.startswith(r"\setcounter", i):
        # swallow command + its brace-group arguments (2 groups each here)
        ngroups = 3 if body.startswith(r"\renewcommand", i) else 2
        # \renewcommand{\thefigure}{A-\arabic{figure}} -> 2 groups
        ngroups = 2
        k = i
        for _ in range(ngroups):
            k = body.index("{", k) + 1
            d = 1
            while d:
                if body[k] == "{":
                    d += 1
                elif body[k] == "}":
                    d -= 1
                k += 1
        i = k
        continue
    if body.startswith(r"\noindent", i):
        i += len(r"\noindent")
        continue
    # plain paragraph text
    nxt = len(body)
    for tok in (r"\section", r"\subsection", r"\paragraph", r"\begin{",
                r"\bibliographystyle", r"\bibliography", r"\maketitle",
                r"\vspace{", r"\appendix", r"\renewcommand",
                r"\setcounter"):
        k = body.find(tok, i + 1)
        if k != -1:
            nxt = min(nxt, k)
    chunk = body[i:nxt]
    for para in re.split(r"\n\s*\n", chunk):
        p = clean_mixed(para)
        if p:
            parts.append(f"<p>{p}</p>")
    i = nxt

# merge run-in \paragraph headings with the following paragraph
merged = [f for f in parts if f != "PARA_OPEN"]
out = []
k = 0
while k < len(merged):
    frag = merged[k]
    if frag.startswith('<p class="par">') and k + 1 < len(merged) \
            and merged[k + 1].startswith("<p>"):
        out.append(frag + merged[k + 1][3:-4] + "</p>")
        k += 2
        continue
    out.append(frag)
    k += 1

doc = "\n".join(out)

KATEX = """
<link rel="stylesheet" href="katex/katex.min.css">
<script defer src="katex/katex.min.js"></script>
<script defer src="katex/contrib/auto-render.min.js"
        onload="renderMathInElement(document.body,{delimiters:[
        {left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}]});"></script>
"""

HTML = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ICLR preview</title>
{KATEX}
<style>
@page {{ size: letter; margin: 1.0in 1.5in; }}
html {{ -webkit-print-color-adjust: exact; }}
body {{ font-family: "Times New Roman", Times, serif; font-size: 10pt;
       line-height: 1.1; width: {TEXTW}in; margin: 0 auto; color: #000;
       text-align: justify; hyphens: auto; }}
/* ICLR: 17pt small-caps title, left aligned; bold author names */
.title {{ font-size: 17pt; font-weight: bold; font-variant: small-caps;
         text-align: left; line-height: 1.15; margin-bottom: 0.08in; }}
.author {{ text-align: center; font-weight: bold; }}
.affil {{ text-align: center; font-size: 9pt; margin-bottom: 0.12in; }}
/* ICLR: headings are small caps -- first level 12pt, second level 10pt;
   one line space before / half line after (11pt baseline) */
h2 {{ font-size: 12pt; font-variant: small-caps; font-weight: bold;
     margin: 0.153in 0 0.055in 0; text-align: left; letter-spacing: 0.02em; }}
h3 {{ font-size: 10pt; font-variant: small-caps; font-weight: bold;
     margin: 0.076in 0 0.045in 0; text-align: left; letter-spacing: 0.02em; }}
/* ICLR: abstract indented 1/2 inch on both sides, 10pt on 11pt baselines */
.abstract {{ width: {TEXTW-1.0}in; margin: 0.18in auto 0.14in auto;
            font-size: 10pt; line-height: 1.1; }}
.abslabel {{ display: block; text-align: center; font-variant: small-caps;
            font-size: 12pt; font-weight: bold; margin-bottom: 0.06in; }}
/* ICLR 2026: paragraphs separated by 1/2 line space (11pt/2 = 5.5pt),
   no first-line indentation. */
p {{ margin: 0 0 5.5pt 0; text-indent: 0; }}
h2 + p, h3 + p, .cap + p, .float + p {{ margin-top: 0; }}
sup.fn {{ font-size: 7.5pt; color: #444; }}
.float {{ margin: 0.07in 0 0.05in 0; text-align: center;
         page-break-inside: avoid; }}
.float img {{ display: block; margin: 0 auto; }}
.cap {{ font-size: 9pt; text-align: left; margin: 0.024in auto;
       width: {TEXTW}in; line-height: 1.2; }}
table {{ border-collapse: collapse; margin: 0.015in auto;
        font-size: 9pt; }}
th {{ border-top: 0.8pt solid #000; border-bottom: 0.4pt solid #000;
     padding: 1.5pt 5pt; font-weight: bold; text-align: left; }}
td {{ padding: 0.8pt 5pt; }}
tbody tr:last-child td {{ border-bottom: 0.8pt solid #000; }}
.eq {{ text-align: center; margin: 0.10in 0; }}
.algbody {{ font-size: 9pt; text-align: left; border-top: 0.8pt solid #000;
           border-bottom: 0.8pt solid #000; padding: 4pt 6pt; margin: 0.05in auto;
           width: {TEXTW}in; }}
ol {{ margin: 0.04in 0 0.06in 0; padding-left: 0.22in; }}
ul.refs {{ font-size: 9pt; padding-left: 0.25in; text-align: left;
          list-style: none; }}
ul.refs li {{ margin-bottom: 3pt; text-indent: -0.25in; }}
ul.elist, ol.elist {{ margin: 0.04in 0 0.08in 0.28in; padding-left: 0.12in; }}
ul.elist li, ol.elist li {{ margin-bottom: 2.5pt; text-align: justify; }}
a.cite {{ color: #000; text-decoration: none; }}
code {{ font-family: "Courier New", monospace; font-size: 9pt; }}
.katex {{ font-size: 1.05em; }}
</style></head>
<body>
{doc}
</body></html>"""

OUT.write_text(HTML, encoding="utf-8")
print(f"wrote {OUT}  ({len(HTML)} bytes)")
