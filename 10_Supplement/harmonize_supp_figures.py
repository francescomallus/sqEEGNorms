import sys
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
SRC, DST = Path(sys.argv[1]), Path(sys.argv[2]); only = [int(a) for a in sys.argv[3:]]
W = 4200; SHAPES = [2150, 2900, 4200, 5000]
for i in (only or range(1, 16)):
    im = Image.open(SRC / f"Figure_S{i}.png").convert("RGB"); w, h = im.size
    box = min(s for s in SHAPES if s >= h * W / w * 0.995) if h * W / w <= SHAPES[-1] * 1.005 else SHAPES[-1]
    sc = min(W / w, box / h); nw, nh = round(w * sc), round(h * sc)
    out = Image.new("RGB", (W, box), "white"); out.paste(im.resize((nw, nh), Image.LANCZOS), ((W - nw) // 2, 0))
    out.save(DST / f"Figure_S{i}.png", optimize=True, dpi=(600, 600)); print(i, (w, h), "->", (nw, nh), "in", (W, box))
