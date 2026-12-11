"""Building blocks of the course documents: result files, numbered figures and tables, citations, diagrams, and PDF
printing with Microsoft Edge (or Chrome) in headless mode.

Needs NumPy, pandas, scikit-learn, Pillow and pypdf (``pip install pypdf``); no PyTorch.
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from domainshift.labels import CLASSES  # noqa: E402
from domainshift.metrics import compute_metrics  # noqa: E402
from domainshift.references import REFERENCES  # noqa: E402

RESULT = ROOT / "result"
CENG = ROOT / "ceng471"
FIGURES = CENG / "figures"
SEEDS = (0, 1, 2)

LABELS = {"baseline": "Baseline (ISIC only)", "smartphone_aug": "Smartphone augmentation",
          "ft_baseline_kall": "Fine-tune (all)", "ft_smartphone_aug_k50": "Aug + fine-tune (k=50)",
          "ft_smartphone_aug_kall": "Aug + fine-tune (all)", "ft_baseline_k50": "Fine-tune (k=50)", "dann": "DANN"}


# ------------------------------------------------------------------------------------------- data
def team() -> dict:
    return json.loads((CENG / "team.json").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULT / "report" / name)


def pad_predictions(run: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(true labels, probabilities) of one method on all PAD-UFES-20 images, out-of-fold, ordered by image."""
    base = RESULT / f"seed{seed}"
    files = ([base / run / "preds_pad_all.npz"] if (base / run).exists()
             else [base / f"{run}_fold{k}" / f"preds_pad_fold{k}.npz" for k in range(5)])
    parts = [np.load(f, allow_pickle=False) for f in files]
    idx = np.concatenate([p["idx"] for p in parts])
    order = np.argsort(idx)
    return (np.concatenate([p["y"] for p in parts])[order], np.concatenate([p["probs"] for p in parts])[order])


def per_class_metrics(run: str) -> dict:
    """Precision, recall, F1 and one-vs-rest AUROC per class on PAD-UFES-20, averaged over the seeds."""
    from sklearn.metrics import roc_auc_score
    rows = {k: [] for k in ("precision", "recall", "f1", "auroc")}
    for seed in SEEDS:
        y, probs = pad_predictions(run, seed)
        m = compute_metrics(y, probs.argmax(1))
        for k in ("precision", "recall", "f1"):
            rows[k].append(m[k])
        rows["auroc"].append([roc_auc_score(y == c, probs[:, c]) for c in range(len(CLASSES))])
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def training_minutes() -> dict:
    """Median GPU minutes per training run of each recipe, and the total over all finished runs."""
    minutes: dict[str, list[float]] = {}
    for done in RESULT.glob("seed*/*/done.json"):
        name = re.sub(r"_fold\d+$", "", done.parent.name)
        minutes.setdefault(name, []).append(float(read_json(done)["minutes"]))
    total = sum(sum(v) for v in minutes.values())
    return {"total_hours": total / 60, "runs": sum(len(v) for v in minutes.values()),
            "median": {k: float(np.median(v)) for k, v in minutes.items()}}


def facts() -> SimpleNamespace:
    """The measured numbers quoted in the course documents, read from the result files."""
    return SimpleNamespace(
        methods=table("table_methods.csv").set_index("run"),
        gap=table("table_domain_gap.csv").query("model == 'Baseline (ISIC only)'").set_index("metric"),
        data=read_json(RESULT / "report" / "dataset_summary.json"),
        gate=read_json(RESULT / "deploy" / "gate" / "gate_report.json"),
        energy=read_json(RESULT / "deploy" / "gate" / "energy_check.json")["calibration"],
        bench=read_json(RESULT / "benchmark" / "benchmark.json"),
        stability=read_json(RESULT / "robustness" / "stability.json"),
        resampling=read_json(FIGURES / "resampling.json")["residual"],
        training=training_minutes(),
    )


def todo(value: str) -> str:
    """Highlights values of team.json that still have to be filled in."""
    return f'<span class="todo">{html.escape(value)}</span>' if str(value).startswith("[") else html.escape(str(value))


def ci(v, lo, hi, nd=3) -> str:
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def pct(v, nd=1) -> str:
    return f"{100 * v:.{nd}f}%"


# ------------------------------------------------------------------------------------------- images
def image_uri(source) -> str:
    """data: URI of a PNG/JPEG file or of a PIL image."""
    if isinstance(source, Image.Image):
        buffer = io.BytesIO()
        source.save(buffer, "PNG", optimize=True)
        data, kind = buffer.getvalue(), "png"
    else:
        path = Path(source)
        data, kind = path.read_bytes(), "jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "png"
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"


def example_rows(figure: str, rows: list[int]) -> Image.Image:
    """The column titles plus the chosen rows (0-11) of a Grad-CAM example figure, so that it fits on a page."""
    page = Image.open(RESULT / "gradcam" / figure).convert("RGB")
    header = page.crop((0, 140, page.width, 168))
    strips = [page.crop((0, 178 + 207 * r + (1 if r > 6 else 0), page.width, 178 + 207 * r + 184)) for r in rows]
    out = Image.new("RGB", (page.width, header.height + sum(s.height for s in strips)), "white")
    y = 0
    for part in [header, *strips]:
        out.paste(part, (0, y))
        y += part.height
    return out


def example_panel(figure: str, row: int) -> Image.Image:
    """The input image (first column) of one row (0-11) of a Grad-CAM example figure."""
    page = Image.open(RESULT / "gradcam" / figure).convert("RGB")
    top = 204 + 207 * row + (1 if row > 6 else 0)
    return page.crop((11, top, 165, top + 154))


# ------------------------------------------------------------------------------------------- diagrams (SVG)
def svg(width: int, height: int, parts: list[str]) -> str:
    defs = ('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#52514e"/></marker></defs>')
    return (f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
            f'style="width:100%;height:auto;font-family:Segoe UI,Arial,sans-serif">{defs}{"".join(parts)}</svg>')


def box(x, y, w, h, text, fill="#eef4fc", stroke="#2a78d6", size=13, radius=6, bold_first=False) -> str:
    lines = text.split("\n")
    top = y + h / 2 - (len(lines) - 1) * size * 0.62
    spans = "".join(
        f'<text x="{x + w / 2}" y="{top + i * size * 1.24 + size * 0.34}" text-anchor="middle" font-size="{size}" '
        f'fill="#0b0b0b"{" font-weight=" + chr(34) + "600" + chr(34) if bold_first and i == 0 else ""}>'
        f'{html.escape(line)}</text>' for i, line in enumerate(lines))
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.4"/>{spans}')


def arrow(points, label="", lx=None, ly=None, size=12, dashed=False) -> str:
    d = "M" + " L".join(f"{x} {y}" for x, y in points)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out = f'<path d="{d}" fill="none" stroke="#52514e" stroke-width="1.5" marker-end="url(#a)"{dash}/>'
    if label:
        x = lx if lx is not None else (points[0][0] + points[-1][0]) / 2
        y = ly if ly is not None else (points[0][1] + points[-1][1]) / 2 - 6
        out += f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}" fill="#52514e">{html.escape(label)}</text>'
    return out


# ------------------------------------------------------------------------------------------- document
CSS = """
@page { size: A4; margin: 19mm 18mm 18mm 18mm;
        @bottom-center { content: counter(page); font: 9pt 'Segoe UI', Arial, sans-serif; color: #6b6a66; } }
@page cover { margin: 0; @bottom-center { content: none; } }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10.4pt/1.45 Cambria, 'Times New Roman', serif; color: #111; margin: 0; }
h1, h2, h3, h4 { font-family: 'Segoe UI', Arial, sans-serif; color: #14335c; break-after: avoid; line-height: 1.25; }
h1 { font-size: 16.5pt; margin: 0 0 9pt; padding-bottom: 4pt; border-bottom: 1.5pt solid #2a78d6; break-before: page; }
h1.flow { break-before: auto; margin-top: 18pt; }
h2 { font-size: 12.6pt; margin: 13pt 0 5pt; }
h3 { font-size: 11pt; margin: 9pt 0 3pt; }
h4 { font-size: 10.4pt; margin: 7pt 0 2pt; }
p { margin: 0 0 6pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 7pt; padding-left: 17pt; }
li { margin-bottom: 2pt; }
code, pre { font-family: Consolas, 'Courier New', monospace; font-size: 8.9pt; }
code { background: #f1f2f4; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f7f9; border: 0.6pt solid #d9dce1; border-radius: 4pt; padding: 6pt 8pt; margin: 4pt 0 8pt;
      white-space: pre-wrap; break-inside: avoid; line-height: 1.32; }
figure { margin: 7pt 0 10pt; break-inside: avoid; text-align: center; }
figure img, figure svg { max-width: 100%; }
.grid { display: grid; gap: 6pt; margin: 0 auto; align-items: start; }
.grid img { width: 100%; display: block; }
.grid span { display: block; margin-top: 2pt; font: 7.9pt/1.3 'Segoe UI', Arial, sans-serif; color: #33383f; }
.todo { background: #fff0a8; padding: 0 2pt; }
figcaption, caption { font: 8.9pt/1.35 'Segoe UI', Arial, sans-serif; color: #33383f; text-align: left; }
figcaption { margin-top: 4pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font: 8.8pt/1.3 'Segoe UI', Arial, sans-serif; }
table.keep { break-inside: avoid; }
caption { caption-side: top; margin-bottom: 4pt; break-after: avoid; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #e9f1fb; border-bottom: 1pt solid #2a78d6; text-align: left; padding: 2.6pt 4pt; font-weight: 600; }
td { border-bottom: 0.5pt solid #dcdfe4; padding: 2.4pt 4pt; vertical-align: top; }
td.num, th.num { text-align: right; white-space: nowrap; }
.eq { display: flex; align-items: center; justify-content: center; margin: 4pt 0 8pt; break-inside: avoid; }
.eq math { font-size: 11pt; font-family: 'Cambria Math', Cambria, serif; }
.eq .no { margin-left: auto; font-size: 9.5pt; color: #444; position: absolute; right: 18mm; }
.eq { position: relative; width: 100%; }
.eq .no { right: 0; }
.note { border-left: 2.5pt solid #eda100; background: #fdf7e8; padding: 5pt 9pt; margin: 6pt 0 9pt; break-inside: avoid; }
.note p { margin: 0; }
.small { font-size: 9pt; text-align: left; }
.toc { font-family: 'Segoe UI', Arial, sans-serif; font-size: 9.4pt; columns: 2; column-gap: 20pt; }
.toc div { display: flex; align-items: baseline; margin-bottom: 1.6pt; break-inside: avoid; }
.toc .l1 { font-weight: 600; margin-top: 5pt; }
.toc .l2 { padding-left: 16pt; color: #222; }
.toc a { color: inherit; text-decoration: none; }
.toc .dots { flex: 1; border-bottom: 0.8pt dotted #9aa0a8; margin: 0 5pt; position: relative; top: -2pt; }
.cover { page: cover; width: 210mm; height: 296mm; padding: 26mm 22mm; display: flex; flex-direction: column;
         break-after: page; font-family: 'Segoe UI', Arial, sans-serif; }
.cover .course { font-size: 12pt; color: #2a78d6; font-weight: 600; letter-spacing: 0.2pt; }
.cover .kind { font-size: 11pt; color: #555; margin-top: 34mm; text-transform: uppercase; letter-spacing: 1.5pt; }
.cover .title { font-size: 25pt; font-weight: 700; color: #14335c; line-height: 1.2; margin: 6mm 0 5mm; }
.cover .sub { font-size: 12.5pt; color: #333; line-height: 1.4; }
.cover table { margin-top: 24mm; font-size: 11pt; width: auto; }
.cover td { border: none; padding: 3pt 14pt 3pt 0; }
.cover .foot { margin-top: auto; font-size: 10pt; color: #555; line-height: 1.5; }
a { color: #1c5cab; }
.refs p { text-indent: -20pt; padding-left: 20pt; text-align: left; font-size: 9.1pt; margin-bottom: 2.4pt; word-break: break-word; }
"""


def md_inline(text: str) -> str:
    """The small Markdown subset used by the reference strings: *italics* and bare URLs."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return re.sub(r"(https?://[^\s<]+?)(?=[.,;]?(\s|$))", r'<a href="\1">\1</a>', text)


class Doc:
    def __init__(self):
        self.parts: list[str] = []
        self.headings: list[tuple[int, str, str, str]] = []  # level, number, title, anchor
        self.counters = [0, 0, 0]
        self.n = {"Figure": 0, "Table": 0, "Equation": 0, "Listing": 0}
        self.labels: dict[str, str] = {}
        self.cited: list[str] = []
        self.appendix = False
        self.fig_scale = 1.0  # multiplies the width of every figure
        self.fig_widths: dict[str, str] = {}  # label -> width that replaces the one given where the figure is added
        self.toc_depth = 2  # deepest heading level listed in the table of contents

    # ---- text -------------------------------------------------------------------------------
    def raw(self, text: str):
        self.parts.append(text)

    def p(self, text: str, cls: str = ""):
        self.raw(f'<p class="{cls}">{text}</p>' if cls else f"<p>{text}</p>")

    def ul(self, items: list[str], ordered: bool = False):
        tag = "ol" if ordered else "ul"
        self.raw(f"<{tag}>" + "".join(f"<li>{i}</li>" for i in items) + f"</{tag}>")

    def note(self, text: str):
        self.raw(f'<div class="note"><p>{text}</p></div>')

    def heading(self, level: int, title: str, numbered: bool = True, flow: bool = False, label: str | None = None):
        number = ""
        if numbered:
            self.counters[level - 1] += 1
            for i in range(level, 3):
                self.counters[i] = 0
            first = chr(ord("A") + self.counters[0] - 1) if self.appendix else str(self.counters[0])
            number = ".".join([first] + [str(c) for c in self.counters[1:level]])
        if label:
            self.labels[label] = f"Section {number}"
        anchor = f"h{len(self.headings)}"
        self.headings.append((level, number, title, anchor))
        cls = ' class="flow"' if flow else ""
        text = f"{number} {title}" if number else title
        self.raw(f'<h{level} id="{anchor}"{cls}>{text}</h{level}>')
        return number

    def start_appendices(self):
        self.appendix = True
        self.counters = [0, 0, 0]

    # ---- numbered objects --------------------------------------------------------------------
    def _number(self, kind: str, label: str | None) -> int:
        self.n[kind] += 1
        if label:
            if label in self.labels:
                raise KeyError(f"label {label} used twice")
            self.labels[label] = f"{kind} {self.n[kind]}"
        return self.n[kind]

    def ref(self, label: str) -> str:
        """Placeholder for "Figure 3" / "Table 5"; filled in when the document is complete."""
        return f"⟦{label}⟧"

    def _width(self, label: str, width: str) -> str:
        return f"{float(self.fig_widths.get(label, width).rstrip('%')) * self.fig_scale:.1f}%"

    def figure(self, label: str, caption: str, source, width: str = "100%"):
        n = self._number("Figure", label)
        width = self._width(label, width)
        if isinstance(source, str) and source.lstrip().startswith("<svg"):
            body = f'<div style="width:{width};margin:0 auto">{source}</div>'
        else:
            body = f'<img style="width:{width}" src="{image_uri(source)}" alt="Figure {n}">'
        self.raw(f"<figure>{body}<figcaption><b>Figure {n}.</b> {caption}</figcaption></figure>")

    def grid(self, label: str, caption: str, items: list[tuple], columns: int, width: str = "100%"):
        """A numbered figure made of several images, each with a short label under it."""
        n = self._number("Figure", label)
        width = self._width(label, width)
        cells = "".join(f'<div><img src="{image_uri(src)}" alt="Figure {n}"><span>{text}</span></div>'
                        for src, text in items)
        self.raw(f'<figure><div class="grid" style="width:{width};grid-template-columns:repeat({columns},1fr)">'
                 f"{cells}</div><figcaption><b>Figure {n}.</b> {caption}</figcaption></figure>")

    def table(self, label: str, caption: str, header: list[str], rows: list[list], num_from: int = 1,
              widths: list[str] | None = None, keep: bool = True):
        n = self._number("Table", label)
        cols = ""
        if widths:
            cols = "<colgroup>" + "".join(f'<col style="width:{w}">' for w in widths) + "</colgroup>"
        head = "".join(f'<th class="{"num" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(header))
        body = "".join("<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{c}</td>'
                                         for i, c in enumerate(r)) + "</tr>" for r in rows)
        self.raw(f'<div class="tablewrap"><table class="{"keep" if keep else ""}"><caption><b>Table {n}.</b> '
                 f"{caption}</caption>{cols}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")

    def equation(self, mathml: str, label: str | None = None):
        n = self._number("Equation", label)
        self.raw(f'<div class="eq"><math display="block">{mathml}</math><span class="no">({n})</span></div>')

    def listing(self, label: str, caption: str, code: str):
        n = self._number("Listing", label)
        self.raw(f'<figure style="text-align:left"><pre>{html.escape(code.strip())}</pre>'
                 f"<figcaption><b>Listing {n}.</b> {caption}</figcaption></figure>")

    # ---- citations ----------------------------------------------------------------------------
    def cite(self, *keys: str) -> str:
        for k in keys:
            if k not in REFERENCES:
                raise KeyError(f"unknown reference {k}")
            if k not in self.cited:
                self.cited.append(k)
        numbers = sorted(self.cited.index(k) + 1 for k in keys)
        return "[" + ", ".join(map(str, numbers)) + "]"

    def references(self):
        self.raw('<div class="refs">' + "".join(
            f"<p>[{i}] {md_inline(REFERENCES[k])}</p>" for i, k in enumerate(self.cited, 1)) + "</div>")

    # ---- assembly -----------------------------------------------------------------------------
    def toc(self, pages: dict[str, int]) -> str:
        rows = []
        for level, number, title, anchor in self.headings:
            if level > self.toc_depth:
                continue
            text = f"{number}&ensp;{title}" if number else title
            page = pages.get(anchor, "00")
            rows.append(f'<div class="l{level}"><a href="#{anchor}">{text}</a><span class="dots"></span>'
                        f"<span>{page}</span></div>")
        return '<div class="toc">' + "".join(rows) + "</div>"

    def body(self) -> str:
        out = "".join(self.parts)
        for label, name in self.labels.items():
            out = out.replace(f"⟦{label}⟧", name)
        missing = re.findall(r"⟦([^⟧]+)⟧", out)
        if missing:
            raise KeyError(f"references to unknown labels: {missing}")
        return out


# ------------------------------------------------------------------------------------------- PDF
def browser() -> str:
    for candidate in (os.environ.get("BROWSER"),
                      r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                      r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                      r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                      shutil.which("msedge"), shutil.which("google-chrome"), shutil.which("chromium")):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit("Microsoft Edge or Chrome is needed to write the PDF (set BROWSER to its path).")


def print_pdf(page: str, out: Path) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source, target = Path(tmp) / "document.html", Path(tmp) / "document.pdf"
        source.write_text(page, encoding="utf-8")
        subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions",
                        f"--user-data-dir={Path(tmp) / 'profile'}", "--no-pdf-header-footer",
                        "--generate-pdf-document-outline", f"--print-to-pdf={target}", source.as_uri()],
                       check=True, capture_output=True, timeout=600)
        if not target.exists() or target.stat().st_size == 0:
            raise SystemExit("the browser did not write the PDF")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, out)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def heading_pages(pdf: Path, headings, start: int) -> dict[str, int]:
    """Page of every level-1 and level-2 heading, searched from page index ``start`` where the body starts."""
    from pypdf import PdfReader
    texts = [_squash(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    pages = {}
    for level, number, title, anchor in headings:
        if level > 2:
            continue
        wanted = _squash(html.unescape(re.sub(r"<[^>]+>", "", f"{number}{title}")))[:40]
        for i in range(start, len(texts)):
            if wanted in texts[i]:
                pages[anchor], start = i + 1, i
                break
        else:
            raise SystemExit(f"heading not found in the PDF: {number} {title}")
    return pages


def page_count(pdf: Path) -> int:
    from pypdf import PdfReader
    return len(PdfReader(str(pdf)).pages)


def build_pdf(doc: Doc, front, out: Path, title: str, extra_css: str = "") -> int:
    """Two passes: the first finds the page of each heading, the second writes them into the table of contents.

    ``front`` is a function (toc_html) -> HTML of the cover, abstract and contents; ``extra_css`` is added after the
    shared style sheet.
    """
    def page(pages):
        return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
                f"<style>{CSS}{extra_css}</style></head><body>{front(doc.toc(pages))}{doc.body()}</body></html>")

    # The body starts on a new page, so it begins right after the cover and contents printed on their own.
    # (No hidden marker text goes into the document.)
    print_pdf(page({}).replace(doc.body(), ""), out)
    start = page_count(out)

    print_pdf(page({}), out)
    pages = heading_pages(out, doc.headings, start)
    print_pdf(page(pages), out)
    again = heading_pages(out, doc.headings, start)
    if again != pages:  # the numbers moved something: one more pass with the final positions
        print_pdf(page(again), out)
    return page_count(out)
