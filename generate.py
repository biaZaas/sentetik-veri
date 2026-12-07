"""Sentetik veri setini Blender'ı arka planda (GUI'siz) parça parça çalıştırarak üretir.

Kullanım:
    python generate.py --n 2000                    # datasets/synthetic altına
    python generate.py --n 8 --out datasets/synthetic_test --samples 16   # hızlı deneme
    python generate.py --preview                   # örnek görüntülere kutu çizip assets/ altına kaydeder

Blender yolu: --blender ya da BLENDER ortam değişkeni (varsayılan: tools/blender-5.3.0-windows-x64/blender.exe).
Her parça ayrı Blender süreci olduğu için bellek sızıntısı birikmez; yarıda kalırsa aynı komut kaldığı yerden sürer.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BLENDER = HERE / "tools" / "blender-5.3.0-windows-x64" / "blender.exe"
CLS_NAMES = {3: "car", 4: "van", 5: "truck", 8: "bus"}


def run(args):
    blender = Path(args.blender or os.environ.get("BLENDER", DEFAULT_BLENDER))
    out = Path(args.out).resolve()
    t0 = time.time()
    for start in range(0, args.n, args.chunk):
        count = min(args.chunk, args.n - start)
        cmd = [str(blender), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1", "-P", str(HERE / "blender_render.py"), "--",
               "--out", str(out), "--start", str(start), "--count", str(count), "--seed", str(args.seed),
               "--samples", str(args.samples), "--device", args.device]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [l for l in r.stdout.splitlines() if l.startswith("[render]")]
        for l in lines[-2:]:
            print(l)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise SystemExit(f"Blender hata kodu {r.returncode}")
        done = len(list((out / "images").glob("*.jpg")))
        el = time.time() - t0
        print(f"== {done}/{args.n} görüntü, geçen {el / 60:.1f} dk", flush=True)
    summarize(out)


def summarize(out: Path):
    from collections import Counter
    cnt, n_img, n_empty = Counter(), 0, 0
    for f in (out / "labels").glob("*.txt"):
        n_img += 1
        rows = [l.split() for l in f.read_text().splitlines() if l.strip()]
        n_empty += not rows
        cnt.update(CLS_NAMES[int(r[0])] for r in rows)
    s = {"images": n_img, "empty_images": n_empty, "boxes": sum(cnt.values()), "boxes_per_class": dict(cnt)}
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))


def preview(out: Path, dst: Path, k: int = 6):
    """Birkaç sentetik görüntüye etiket kutularını çizer (etiketlerin doğruluğunu gözle kontrol için)."""
    import cv2
    import numpy as np
    dst.mkdir(parents=True, exist_ok=True)
    cols = {3: (0, 220, 255), 4: (255, 160, 0), 5: (60, 60, 255), 8: (0, 255, 0)}
    imgs = sorted((out / "images").glob("*.jpg"))[:k]
    tiles = []
    for p in imgs:
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        for l in (out / "labels" / f"{p.stem}.txt").read_text().splitlines():
            c, x, y, bw, bh = l.split(); c = int(c)
            x0, y0 = int((float(x) - float(bw) / 2) * w), int((float(y) - float(bh) / 2) * h)
            x1, y1 = int((float(x) + float(bw) / 2) * w), int((float(y) + float(bh) / 2) * h)
            cv2.rectangle(im, (x0, y0), (x1, y1), cols[c], 2)
            cv2.putText(im, CLS_NAMES[c], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cols[c], 1, cv2.LINE_AA)
        cv2.imwrite(str(dst / f"{p.stem}_boxes.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        tiles.append(cv2.resize(im, (640, 480)))
    if tiles:
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(str(dst / "synthetic_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Önizleme: {dst / 'synthetic_grid.jpg'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "datasets" / "synthetic"))
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=32, help="Cycles örnek sayısı (denoise açık)")
    ap.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    ap.add_argument("--blender", default=None)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    if args.preview:
        preview(Path(args.out), HERE / "assets", 6)
    else:
        run(args)


if __name__ == "__main__":
    main()
