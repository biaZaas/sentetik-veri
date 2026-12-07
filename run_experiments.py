"""Gerçek-only vs gerçek+sentetik karşılaştırma deneylerini çalıştırır.

drone-yolo projesinin eğitim/değerlendirme kodunu (train.train_and_evaluate) ve VisDrone verisini
yeniden kullanır; drone-yolo'nun kendi sonuçlarına yazmaz.

Deneyler (hepsi: yolo11s COCO ağırlıklarından, 640 px, batch 16, seed 0, aynı val seti):
    A_full  : VisDrone train %100
    B_full  : VisDrone train %100 + sentetik
    A_10    : VisDrone train %10 (seed 0 ile seçilen sabit alt küme)
    B_10    : VisDrone train %10 + sentetik
    S_only  : yalnızca sentetik (alan farkını/domain gap'i görmek için tanılama)
    C_10    : S_only ağırlıklarından başlayıp VisDrone train %10 ile ince ayar (ön eğitim stratejisi)

Kullanım:
    python run_experiments.py --only A_10 B_10 --epochs-10 50
    python run_experiments.py                 # hepsi (sonucu olanlar atlanır)
    python run_experiments.py --only A_10 B_10 --seed 1   # tekrar: results/A_10_seed1, B_10_seed1

--seed yalnızca eğitim tohumunu (ağırlık başlatma, augmentasyon, veri sırası) değiştirir; %10'luk
gerçek alt küme her zaman seed 0 ile seçilen aynı görüntülerdir. Böylece seed'ler arasındaki fark
yalnızca eğitim rastgeleliğini gösterir. seed 0 dışındaki çalıştırmalar <deney>_seed<N> adıyla kaydedilir.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRONE_YOLO = Path(os.environ.get("DRONE_YOLO", HERE.parent / "drone-yolo")).resolve()
sys.path.insert(0, str(DRONE_YOLO))
from common import DEFAULT_DATA_ROOT, write_dataset_yaml  # noqa: E402  (drone-yolo/common.py)

REAL_ROOT = Path(os.environ.get("VISDRONE_ROOT", DEFAULT_DATA_ROOT)).resolve()
REAL_TRAIN = "VisDrone2019-DET-train/images"
SYN = (HERE / "datasets" / "synthetic" / "images").resolve()


def real_subset(frac: float, seed: int = 0) -> Path:
    """VisDrone train'den sabit bir alt küme seçer ve görüntü listesini txt olarak yazar."""
    imgs = sorted((REAL_ROOT / REAL_TRAIN).glob("*.jpg"))
    k = round(len(imgs) * frac)
    pick = sorted(random.Random(seed).sample(imgs, k))
    out = HERE / "splits" / f"real_{int(frac * 100)}pct_seed{seed}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(p.as_posix() for p in pick) + "\n", encoding="utf-8")
    return out


def experiments(e_full: int, e_10: int):
    r10 = real_subset(0.10).as_posix()
    syn = SYN.as_posix()
    return {
        "A_full": ([REAL_TRAIN], e_full),
        "B_full": ([REAL_TRAIN, syn], e_full),
        "A_10": ([r10], e_10),
        "B_10": ([r10, syn], e_10),
        "S_only": ([syn], e_10),
        # Sentetikle ön eğitim -> gerçek %10 ile ince ayar (S_only'nin best.pt'sinden başlar)
        "C_10": ([r10], e_10, str(HERE / "runs" / "S_only" / "weights" / "best.pt")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs-full", type=int, default=30)
    ap.add_argument("--epochs-10", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from train import train_and_evaluate  # drone-yolo/train.py

    exps = experiments(args.epochs_full, args.epochs_10)
    for name in (args.only or list(exps)):  # --only verilen sırayla çalışır
        train, epochs, *init = exps[name]
        model = init[0] if init else args.model
        run = name if args.seed == 0 else f"{name}_seed{args.seed}"  # eski sonuçların üzerine yazılmaz
        if (HERE / "results" / run / "metrics.json").exists():
            print(f"[{run}] sonuç var, atlanıyor")
            continue
        yaml = write_dataset_yaml(REAL_ROOT, HERE / "configs" / f"{name}.yaml", train=train)
        print(f"[{run}] train={train} epochs={epochs} seed={args.seed}", flush=True)
        s = train_and_evaluate(model, yaml, epochs, args.imgsz, args.batch, args.device, run,
                               workers=args.workers, seed=args.seed, patience=1000,
                               project=HERE / "runs", results_dir=HERE / "results")
        print(f"[{run}] ÖLÇÜLEN val mAP50={s['mAP50']:.4f} mAP50-95={s['mAP50_95']:.4f}", flush=True)


if __name__ == "__main__":
    main()
