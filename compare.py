"""results/*/metrics.json dosyalarından karşılaştırma tablosu üretir (results/comparison.md).

Araç mAP'i = car, van, truck, bus sınıflarının mAP ortalaması (sınıf bazlı değerlerden;
Ultralytics'in tüm-sınıf ortalamasıyla aynı yöntem). Sentetik veride otobüs olmadığı için ayrıca
car/van/truck ortalaması da verilir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["A_full", "B_full", "A_10", "B_10", "C_10", "S_only"]
DESC = {
    "A_full": "Gerçek %100",
    "B_full": "Gerçek %100 + sentetik",
    "A_10": "Gerçek %10",
    "B_10": "Gerçek %10 + sentetik",
    "C_10": "Sentetikle ön eğitim → gerçek %10 ince ayar",
    "S_only": "Yalnızca sentetik",
}
VEH4 = ["car", "van", "truck", "bus"]
VEH3 = ["car", "van", "truck"]


def mean_of(pc, classes, key):
    vals = [pc[c][key] for c in classes if c in pc]
    return sum(vals) / len(vals) if vals else float("nan")


def sanitize(f: Path, m: dict) -> dict:
    """metrics.json içindeki mutlak yolları proje-göreli yapar (kişisel yol yayımlanmasın)."""
    txt = f.read_text(encoding="utf-8")
    clean = txt.replace(HERE.as_posix() + "/", "").replace(str(HERE).replace("\\", "\\\\") + "\\\\", "")
    if clean != txt:
        f.write_text(clean, encoding="utf-8")
        m = json.loads(clean)
    md = f.with_name("metrics.md")  # model sütununda başlangıç ağırlığının mutlak yolu olabilir
    if md.exists():
        t = md.read_text(encoding="utf-8")
        c = t.replace(HERE.as_posix() + "/", "").replace(str(HERE) + "\\", "")
        if c != t:
            md.write_text(c, encoding="utf-8")
    return m


def main():
    rows, per = [], []
    for name in ORDER:
        f = HERE / "results" / name / "metrics.json"
        if not f.exists():
            continue
        m = sanitize(f, json.loads(f.read_text(encoding="utf-8")))
        pc = {c["class"]: c for c in m["per_class"]}
        rows.append(f"| {name} | {DESC[name]} | {m['epochs']} | {m['train_time_min']} | "
                    f"{m['mAP50']:.3f} | {m['mAP50_95']:.3f} | "
                    f"{mean_of(pc, VEH4, 'mAP50'):.3f} | {mean_of(pc, VEH4, 'mAP50_95'):.3f} | "
                    f"{mean_of(pc, VEH3, 'mAP50'):.3f} |")
        per.append(f"| {name} | " + " | ".join(f"{pc[c]['mAP50']:.3f}" if c in pc else "-" for c in VEH4) + " |")
    md = ["| Deney | Eğitim verisi | Epoch | Süre (dk) | mAP50 (10 sınıf) | mAP50-95 (10 sınıf) | "
          "mAP50 (araç: car/van/truck/bus) | mAP50-95 (araç) | mAP50 (car/van/truck) |",
          "|---|---|---|---|---|---|---|---|---|", *rows, "",
          "Sınıf bazında mAP50:", "",
          "| Deney | car | van | truck | bus |", "|---|---|---|---|---|", *per]
    out = HERE / "results" / "comparison.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
