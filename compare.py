"""results/*/metrics.json dosyalarından karşılaştırma tablosu üretir (results/comparison.md).

Araç mAP'i = car, van, truck, bus sınıflarının mAP ortalaması (sınıf bazlı değerlerden;
Ultralytics'in tüm-sınıf ortalamasıyla aynı yöntem). Sentetik veride otobüs olmadığı için ayrıca
car/van/truck ortalaması da verilir.

Tekrar çalıştırmalar (<deney>_seed<N>) varsa, seed 0 dahil hepsinin ortalama ± standart sapması
results/seeds.md dosyasına yazılır (örneklem std, n-1).
"""
from __future__ import annotations

import json
import statistics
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


def load(name):
    f = HERE / "results" / name / "metrics.json"
    if not f.exists():
        return None
    m = sanitize(f, json.loads(f.read_text(encoding="utf-8")))
    m["pc"] = {c["class"]: c for c in m["per_class"]}
    return m


def ms(vals):
    """ortalama ± örneklem std (3 ondalık)."""
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{statistics.mean(vals):.3f} ± {sd:.3f}"


def seeds_table():
    metrics = [("mAP50 (10 sınıf)", lambda m: m["mAP50"]),
               ("mAP50-95 (10 sınıf)", lambda m: m["mAP50_95"]),
               ("mAP50 (araç)", lambda m: mean_of(m["pc"], VEH4, "mAP50")),
               ("mAP50-95 (araç)", lambda m: mean_of(m["pc"], VEH4, "mAP50_95")),
               *[(f"{c} mAP50", lambda m, c=c: m["pc"][c]["mAP50"]) for c in VEH4]]
    runs = {}
    for base in ["A_10", "B_10"]:
        found = [(0, load(base))] + [(s, load(f"{base}_seed{s}")) for s in range(1, 10)]
        runs[base] = [(s, m) for s, m in found if m]
    if all(len(v) < 2 for v in runs.values()):
        return None
    md = ["Seed başına değerler:", "",
          "| Deney | Seed | " + " | ".join(n for n, _ in metrics) + " | Süre (dk) |",
          "|---|---|" + "---|" * len(metrics) + "---|"]
    for base, lst in runs.items():
        for s, m in lst:
            md.append(f"| {base} | {s} | " + " | ".join(f"{f(m):.3f}" for _, f in metrics)
                      + f" | {m['train_time_min']} |")
    md += ["", "Ortalama ± standart sapma (örneklem, n-1):", "",
           "| Metrik | " + " | ".join(f"{b} (n={len(l)})" for b, l in runs.items()) + " | Fark (B − A) |",
           "|---|" + "---|" * len(runs) + "---|"]
    for n, f in metrics:
        a = [f(m) for _, m in runs["A_10"]]
        b = [f(m) for _, m in runs["B_10"]]
        md.append(f"| {n} | {ms(a)} | {ms(b)} | {statistics.mean(b) - statistics.mean(a):+.3f} |")
    return md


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
    sd = seeds_table()
    if sd:
        (HERE / "results" / "seeds.md").write_text("\n".join(sd) + "\n", encoding="utf-8")
        print("\n" + "\n".join(sd))


if __name__ == "__main__":
    main()
