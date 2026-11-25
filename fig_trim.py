"""Shared final step of the five main-figure builders: trim a saved figure (PDF and PNG) to its content and add the same
white margin on all four sides (PAD x content width), so that every figure has equal margins and no stray white bands.
Usage in a builder: from fig_trim import trim_figure; trim_figure(out_dir / "Figure_N")   (stem without extension)."""
from pathlib import Path
import numpy as np
PAD = 0.012
WIDTH_MM = 183.0          # Nature double-column width; every main figure is saved at exactly this width (max height 247 mm)


def _trim_pdf(path):
    import fitz
    src = fitz.open(path); pg = src[0]; r = pg.rect; z = 0.5 if r.width > 2000 else 1.0
    pix = pg.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
    ys, xs = np.where((a < 247).any(axis=2))
    x0, x1, y0, y1 = xs.min() / z, (xs.max() + 1) / z, ys.min() / z, (ys.max() + 1) / z
    w, h = x1 - x0, y1 - y0; p = PAD * w
    k = WIDTH_MM / 25.4 * 72 / (w + 2 * p)
    d = fitz.open(); n = d.new_page(width=(w + 2 * p) * k, height=(h + 2 * p) * k)
    n.show_pdf_page(fitz.Rect(p * k, p * k, (p + w) * k, (p + h) * k), src, 0, clip=fitz.Rect(x0, y0, x1, y1))
    print("page %.1f x %.1f mm (max height 247)" % (n.rect.width / 72 * 25.4, n.rect.height / 72 * 25.4), flush=True)
    sz = {}
    for b in n.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            for sp in l["spans"]:
                if sp["text"].strip(): sz[round(sp["size"], 1)] = sz.get(round(sp["size"], 1), 0) + 1
    print("text sizes in pt at final size (size: count):", dict(sorted(sz.items())), flush=True)
    tmp = Path(path).with_suffix(".trim.pdf"); d.save(tmp); src.close(); tmp.replace(path)


def _trim_png(path):
    from PIL import Image, ImageChops
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path); dpi = im.info.get("dpi"); im = im.convert("RGB")
    bb = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L").point(lambda v: 255 if v > 8 else 0).getbbox()
    c = im.crop(bb); p = int(round(PAD * c.size[0])); out = Image.new("RGB", (c.size[0] + 2 * p, c.size[1] + 2 * p), (255, 255, 255)); out.paste(c, (p, p))
    out.save(path, dpi=(out.size[0] / (WIDTH_MM / 25.4),) * 2)


def trim_figure(stem):
    stem = Path(stem)
    for ext, f in ((".pdf", _trim_pdf), (".png", _trim_png)):
        if stem.with_suffix(ext).exists(): f(stem.with_suffix(ext)); print("trimmed", stem.with_suffix(ext), flush=True)
