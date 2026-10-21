"""Render paper/preview.html with Playwright Chromium.

Produces
  * preview.pdf          -- letter, 1in top/bottom, 1.5in left/right (ICLR text area)
  * _body.png            -- full-page screenshot of the main body only (page measure)
  * _full.png            -- full-page screenshot of the whole document
and prints the measured main-body height in inches / pages.

Usage:
  ./.venv/Scripts/python.exe paper/render_pdf.py
"""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PREVIEW = ROOT / "preview.html"
BODY = ROOT / "_body.html"

# ICLR 2026 counts 9 pages for the MAIN TEXT of the initial submission
# (10 only for rebuttal / camera ready).  The reproducibility, ethics and
# LLM-disclosure statements, the references and the appendix are not counted,
# so the body used for the page measurement stops at the first of them.
CUT_MARKERS = ("<h2>Reproducibility Statement</h2>", "<h2>References</h2>",
               "<h2>Ethics Statement</h2>", "<h2>LLM Disclosure</h2>")

# ICLR letter text area: 5.5in wide, 9in tall  (8pt == 96dpi CSS px)
PX_PER_IN = 96.0
CONTENT_H_IN = 9.0


def wait_katex(page):
    """Wait until KaTeX has replaced every math span."""
    try:
        page.wait_for_function(
            "() => document.querySelectorAll('.katex').length > 5",
            timeout=20000)
    except Exception:
        pass
    page.wait_for_timeout(600)


def build_body():
    # keep the preview in sync with the LaTeX source before measuring
    deps = [ROOT / "main.tex", ROOT / "tex2preview.py", ROOT / "refs.bib"]
    if (not PREVIEW.exists()
            or any(PREVIEW.stat().st_mtime < d.stat().st_mtime for d in deps)):
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "tex2preview.py")],
                       cwd=str(ROOT), check=True)
    html = PREVIEW.read_text(encoding="utf-8")
    cut = len(html)          # stop at whichever uncounted section comes first
    for mk in CUT_MARKERS:
        k = html.find(mk)
        if k != -1:
            cut = min(cut, k)
    if cut < len(html):
        html = html[:cut] + "</body></html>"
    BODY.write_text(html, encoding="utf-8")


def main():
    build_body()
    with sync_playwright() as p:
        br = p.chromium.launch()
        # ---- main-body-only measure -------------------------------------
        pg = br.new_page(viewport={"width": 816, "height": 1200},
                         device_scale_factor=1.0)
        pg.goto(BODY.as_uri())
        wait_katex(pg)
        pg.screenshot(path=str(ROOT / "_body.png"), full_page=True)
        h_px = pg.evaluate("document.body.scrollHeight")
        # ---- whole document ---------------------------------------------
        pg2 = br.new_page(viewport={"width": 816, "height": 1200},
                          device_scale_factor=1.0)
        pg2.goto(PREVIEW.as_uri())
        wait_katex(pg2)
        pg2.screenshot(path=str(ROOT / "_full.png"), full_page=True)
        pg2.emulate_media(media="print")
        pg2.pdf(path=str(ROOT / "preview.pdf"), format="Letter",
                print_background=True,
                margin={"top": "1.0in", "bottom": "1.0in",
                        "left": "1.5in", "right": "1.5in"})
        h_full = pg2.evaluate("document.body.scrollHeight")
        br.close()

    body_in = h_px / PX_PER_IN
    print(f"body height      : {h_px} px = {body_in:.2f} in "
          f"= {body_in / CONTENT_H_IN:.2f} pages")
    print(f"full doc height  : {h_full} px = {h_full / PX_PER_IN:.2f} in "
          f"= {h_full / PX_PER_IN / CONTENT_H_IN:.2f} pages")
    print("wrote preview.pdf, _body.png, _full.png")


if __name__ == "__main__":
    main()
