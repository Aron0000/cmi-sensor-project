# -*- coding: utf-8 -*-
"""Render paper/main.tex to paper/main.md (reading / diff-friendly mirror).

Keeps the Markdown in sync automatically: numbering, author-year citations and
the reference list all come from the same resolvers that tex2preview.py uses,
so nothing has to be maintained by hand.

Run:  ./.venv/Scripts/python.exe paper/tex2md.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tex2preview as T          # noqa: E402  (provides REFS / BIBENT / CITED)

TEX = ROOT / "main.tex"
OUT = ROOT / "main.md"


# ----------------------------------------------------------------- text ---
def md_cites(t):
    def rep(m):
        kind = m.group(1) or "p"
        keys = [k.strip() for k in m.group(2).split(",") if k.strip()]
        items = [f"{T._cite_label(k)}, {T.BIBENT.get(k, {}).get('year', '')}"
                 for k in keys]
        if kind == "t":
            return "; ".join(f"{T._cite_label(k)} "
                             f"({T.BIBENT.get(k, {}).get('year', '')})"
                             for k in keys)
        return "(" + "; ".join(items) + ")"
    return re.sub(r"\\cite(t|p|alp|alt)?\{([^}]*)\}", rep, t)


def md_text(t):
    """LaTeX fragment (may contain $math$) -> Markdown."""
    t = md_cites(t)
    t = re.sub(r"\\footnote\{", " [", t)
    parts = re.split(r"(\$[^$]+\$)", t)
    out = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 2:
            out.append(p)
            continue
        s = p
        s = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"*\1*", s)
        s = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", s)
        s = re.sub(r"\\texttt\{([^{}]*)\}", r"`\1`", s)
        s = re.sub(r"\\textsc\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\label\{[^}]*\}", "", s)
        s = re.sub(r"\\eqref\{([^}]*)\}",
                   lambda m: "(" + T.REFS.get(m.group(1), "?") + ")", s)
        s = re.sub(r"\\ref\{([^}]*)\}",
                   lambda m: T.REFS.get(m.group(1), "?"), s)
        s = s.replace("~", " ")
        s = re.sub(r"\\url\{([^}]*)\}", r"<\1>", s)
        s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
        s = s.replace(r"\#", "#").replace(r"\\ ", " ")
        s = s.replace("---", "\u2014").replace("--", "\u2013")
        s = re.sub(r"\\[,;:!]", "", s)
        s = re.sub(r"\\([a-zA-Z]+)", "", s)
        s = re.sub(r"\s+", " ", s)
        out.append(s)
    return "".join(out).strip()


def grab(s, i):
    assert s[i] == "{", s[i:i + 20]
    d, j = 0, i
    while j < len(s):
        if s[j] == "{":
            d += 1
        elif s[j] == "}":
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced")


# ----------------------------------------------------------------- walk ---
src = re.sub(r"(?m)^%.*$", "", TEX.read_text(encoding="utf-8"))
title, _ = grab(src[src.index(r"\title") + 6:], 0)
body = src.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]

md = []
sec = sub = fig = tab = 0
app = 0
in_app = False


def head():
    if in_app:
        return chr(ord("A") + app - 1)
    return str(sec)


i = 0
while i < len(body):
    if body.startswith(r"\maketitle", i):
        md.append(f"# {md_text(title)}\n")
        md.append("**LI Huanrong** — City University of Hong Kong, "
                  "Hong Kong SAR, China\n")
        i += len(r"\maketitle")
        continue
    if body.startswith(r"\begin{abstract}", i):
        j = body.index(r"\end{abstract}", i)
        md.append("## Abstract\n")
        md.append(md_text(body[i + len(r"\begin{abstract}"):j]) + "\n")
        i = j + len(r"\end{abstract}")
        continue
    if body.startswith(r"\appendix", i):
        in_app = True
        app = 0
        fig = tab = 0
        i += len(r"\appendix")
        continue
    if body.startswith(r"\section", i):
        k = i + 8
        star = body[k:k + 1] == "*"
        if star:
            k += 1
        lab, i = grab(body, k)
        if star:
            md.append(f"\n## {md_text(lab)}\n")
            continue
        if in_app:
            app += 1
        else:
            sec += 1
        sub = 0
        md.append(f"\n## {'ABCDE'[app - 1] if in_app else sec}. "
                  f"{md_text(lab)}\n")
        continue
    if body.startswith(r"\subsection", i):
        lab, i = grab(body, i + 11)
        sub += 1
        num = f"{chr(ord('A') + app - 1)}.{sub}" if in_app else f"{sec}.{sub}"
        md.append(f"\n### {num} {md_text(lab)}\n")
        continue
    if body.startswith(r"\paragraph", i):
        lab, i = grab(body, i + 10)
        md.append(f"\n**{md_text(lab.strip().rstrip('.').strip())}.** ")
        continue
    if body.startswith((r"\begin{enumerate}", r"\begin{itemize}"), i):
        env = "enumerate" if body.startswith(r"\begin{enumerate}", i) \
            else "itemize"
        j = body.index(r"\end{%s}" % env, i)
        blk = body[i + len(r"\begin{%s}" % env):j]
        n = 0
        for it in re.split(r"\\item\b", blk)[1:]:
            n += 1
            bullet = f"{n}." if env == "enumerate" else "-"
            md.append(f"{bullet} {md_text(it)}\n")
        md.append("")
        i = j + len(r"\end{%s}" % env)
        continue
    if body.startswith(r"\begin{figure}", i):
        j = body.index(r"\end{figure}", i)
        blk = body[i:j]
        m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", blk)
        cap, _ = grab(blk, blk.index(r"\caption") + 8)
        fig += 1
        md.append(f"\n![Figure {'A' if in_app else ''}{fig}]"
                  f"({m.group(1).replace('.pdf', '.png')})\n")
        md.append(f"*Figure {'A' if in_app else ''}{fig}.* {md_text(cap)}\n")
        i = j + len(r"\end{figure}")
        continue
    if body.startswith(r"\begin{table}", i):
        j = body.index(r"\end{table}", i)
        blk = body[i:j]
        cap, _ = grab(blk, blk.index(r"\caption") + 8)
        m = re.search(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}",
                      blk, re.S)
        ncol = len([c for c in m.group(1) if c in "lcrp"])
        rows = []
        for raw in m.group(2).split(r"\\"):
            raw = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", raw)
            if not raw.strip():
                continue
            cells = [c.strip() for c in raw.split("&")]
            if any(cells):
                rows.append(cells)
        tab += 1
        md.append("")
        md.append(f"*Table {'A' if in_app else ''}{tab}.* {md_text(cap)}\n")
        for r_i, r in enumerate(rows):
            r = r + [""] * (ncol - len(r))
            md.append("| " + " | ".join(md_text(c) for c in r) + " |")
            if r_i == 0:
                md.append("|" + "---|" * ncol)
        md.append("")
        i = j + len(r"\end{table}")
        continue
    if body.startswith(r"\begin{equation}", i):
        j = body.index(r"\end{equation}", i)
        inner = re.sub(r"\\label\{[^}]*\}", "", body[i + 16:j])
        md.append("\n$$" + inner.strip() + "$$\n")
        i = j + len(r"\end{equation}")
        continue
    if body.startswith(r"\bibliographystyle", i):
        i = body.index("\n", i)
        continue
    if body.startswith(r"\bibliography", i):
        md.append("\n## References\n")
        for key in sorted(T.CITED, key=T._ref_sort_key):
            f = T.BIBENT.get(key, {})
            venue = (f.get("booktitle") or f.get("journal")
                     or f.get("institution", ""))
            line = (f"{T._bib_authors(key)} ({f.get('year', '')}). "
                    f"{f.get('title', '')}.")
            if venue:
                line += f" *{venue}*"
            if f.get("volume"):
                line += f", {f['volume']}"
                if f.get("number"):
                    line += f"({f['number']})"
            if f.get("pages"):
                line += f", {f['pages'].replace('--', '-')}"
            md.append(f"- {line}.")
        i = body.index("}", i) + 1
        continue
    for tok in (r"\addcontentsline", r"\vspace{", r"\noindent",
                r"\renewcommand", r"\setcounter"):
        if body.startswith(tok, i):
            k = i
            if tok.endswith("{"):
                k = body.index("}", k) + 1
            else:
                for _ in range(3 if tok == r"\addcontentsline" else 2):
                    k = body.index("{", k) + 1
                    d = 1
                    while d:
                        if body[k] == "{":
                            d += 1
                        elif body[k] == "}":
                            d -= 1
                        k += 1
            i = k
            break
    else:
        nxt = len(body)
        for tok in (r"\section", r"\subsection", r"\paragraph", r"\begin{",
                    r"\bibliographystyle", r"\bibliography", r"\maketitle",
                    r"\vspace{", r"\appendix", r"\renewcommand",
                    r"\setcounter", r"\addcontentsline", r"\noindent"):
            k = body.find(tok, i + 1)
            if k != -1:
                nxt = min(nxt, k)
        chunk = body[i:nxt]
        for para in re.split(r"\n\s*\n", chunk):
            p = md_text(para)
            if p:
                md.append(p + "\n")
        i = nxt
        continue

OUT.write_text("\n".join(md), encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
