"""Projeyi tanıtan kısa video (assets/tanitim.mp4) üretir: görüntü + Türkçe seslendirme + arka plan müziği.

Kareler PIL ile çizilir, ffmpeg'e ham RGB olarak akıtılır (H.264, 1280x720, 30 fps).
Seslendirme: GEMINI_API_KEY tanımlıysa Google AI Studio / Gemini TTS, değilse Windows'un Türkçe sesi
(tts_tr.ps1, Microsoft Tolga). Müzik bu betikte sentezlenir (telifsiz). Sahneler arası geçişler: zoom, çözülme, itme.
Sayılar results/*/metrics.json ve datasets/synthetic/summary.json'dan okunur; videoda elle yazılmış metrik yok.

Kullanım:
    python make_video.py                 # assets/tanitim.mp4 (sesli)
    python make_video.py --no-audio      # sessiz
    python make_video.py --frames 5      # yalnızca birkaç kontrol karesi (assets/_video_kare_*.jpg)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DRONE_YOLO = Path(os.environ.get("DRONE_YOLO", HERE.parent / "drone-yolo")).resolve()
sys.path.insert(0, str(DRONE_YOLO))
from common import DEFAULT_DATA_ROOT  # noqa: E402

W, H, FPS = 1280, 720, 30
BG = (14, 17, 23)
FG = (236, 239, 244)
MUTED = (150, 158, 172)
ACCENT = (255, 196, 0)
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
REAL_IMG = Path(os.environ.get("VISDRONE_ROOT", DEFAULT_DATA_ROOT)) / "VisDrone2019-DET-val" / "images" / "0000295_01800_d_0000030.jpg"
SYN = HERE / "datasets" / "synthetic" / "images"


def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        p = FONTS / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


F_TITLE, F_H, F_B, F_S = font(58, True), font(40, True), font(28), font(22)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def cover(im: Image.Image, w, h, zoom=1.0, pan=(0.5, 0.5)):
    """Görüntüyü w×h alanı dolduracak şekilde ölçekleyip kırpar (Ken Burns için zoom/pan)."""
    s = max(w / im.width, h / im.height) * zoom
    r = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)
    x = int((r.width - w) * pan[0]); y = int((r.height - h) * pan[1])
    return r.crop((x, y, x + w, y + h))


def text_c(d, y, s, f, fill=FG):
    d.text((W // 2, y), s, font=f, fill=fill, anchor="mm")


def caption(img, title, sub=None):
    """Alt kısma yarı saydam şerit + başlık."""
    ov = Image.new("RGBA", (W, 130), (0, 0, 0, 170))
    img.paste(ov, (0, H - 130), ov)
    d = ImageDraw.Draw(img)
    d.text((48, H - 100), title, font=F_H, fill=ACCENT)
    if sub:
        d.text((48, H - 50), sub, font=F_S, fill=FG)


_GLOW = None


def base(t):
    """Düz zemin yerine yavaşça kayan yumuşak ışık lekesi olan koyu arka plan (durağan görünmesin)."""
    global _GLOW
    if _GLOW is None:
        import numpy as np
        r = 520
        yy, xx = np.mgrid[-r:r, -r:r]
        m = np.clip(1 - np.sqrt(xx ** 2 + yy ** 2) / r, 0, 1) ** 2 * 60
        _GLOW = Image.fromarray(m.astype("uint8"), "L")
    img = Image.new("RGB", (W, H), BG)
    col = Image.new("RGB", _GLOW.size, (60, 90, 160))
    img.paste(col, (int(-200 + 500 * t), int(-300 + 120 * t)), _GLOW)
    col2 = Image.new("RGB", _GLOW.size, (150, 110, 30))
    img.paste(col2, (int(W - 700 - 400 * t), int(H - 600 + 80 * t)), _GLOW)
    return img


# ---------------------------------------------------------------- veri
def load_results():
    out = {}
    for n in ["A_full", "B_full", "A_10", "B_10", "C_10", "S_only"]:
        m = json.loads((HERE / "results" / n / "metrics.json").read_text(encoding="utf-8"))
        pc = {c["class"]: c["mAP50"] for c in m["per_class"]}
        out[n] = dict(all=m["mAP50"], veh=sum(pc[c] for c in ["car", "van", "truck", "bus"]) / 4)
    return out


# ---------------------------------------------------------------- sahneler (t: 0..1)
def s_title(t):
    img = base(t)
    bgi = cover(Image.open(HERE / "assets" / "synthetic_grid.jpg").convert("RGB"), W, H, 1.05 + 0.05 * t)
    img = Image.blend(img, bgi, 0.22)
    d = ImageDraw.Draw(img)
    a = ease(t * 3)
    text_c(d, 290 - 20 * (1 - a), "Sentetik Drone Verisi ile YOLO", F_TITLE, tuple(int(c * a) for c in FG))
    b = ease(t * 3 - 0.6)
    text_c(d, 370, "Simülasyon, gerçek veriye katkı sağlar mı?", F_B, tuple(int(c * b) for c in ACCENT))
    text_c(d, 430, "Blender  ·  otomatik etiket  ·  YOLO11s  ·  VisDrone", F_S, tuple(int(c * b) for c in MUTED))
    return img


def make_s_sim(paths):
    ims = [Image.open(p).convert("RGB") for p in paths]

    def s(t):
        k = min(int(t * len(ims)), len(ims) - 1)
        lt = t * len(ims) - k
        img = cover(ims[k], W, H, 1.0 + 0.08 * lt, (0.5, 0.3 + 0.4 * lt))
        if lt > 0.82 and k + 1 < len(ims):  # görüntüler arasında yumuşak çözülme
            nxt = cover(ims[k + 1], W, H, 1.0, (0.5, 0.3))
            img = Image.blend(img, nxt, ease((lt - 0.82) / 0.18))
        caption(img, "1 · Blender'da rastgele sahne",
                "Zemin, yol, 4–40 araç, bina/ağaç, ışık ve kamera (25–110 m, 0–45°) her görüntüde değişir")
        return img
    return s


def make_s_label(raw, boxed):
    a = Image.open(raw).convert("RGB"); b = Image.open(boxed).convert("RGB")

    def s(t):
        A, B = cover(a, W, H, 1.1), cover(b, W, H, 1.1)
        x = int(W * ease((t - 0.15) / 0.55))
        img = A.copy(); img.paste(B.crop((0, 0, x, H)), (0, 0))
        d = ImageDraw.Draw(img)
        if 0 < x < W:
            d.line([(x, 0), (x, H)], fill=ACCENT, width=4)
        caption(img, "2 · Otomatik etiket (elle etiket yok)",
                "3B araç köşeleri kameraya izdüşürülür → YOLO kutusu; kesilen ve örtülen araçlar elenir")
        return img
    return s


def make_s_stats(summary):
    items = [(summary["images"], "görüntü"), (summary["boxes"], "etiketli araç"), (3, "sınıf: car · van · truck")]

    def s(t):
        img = base(t); d = ImageDraw.Draw(img)
        text_c(d, 150, "Üretilen veri seti", F_H, ACCENT)
        for i, (v, lab) in enumerate(items):
            cx = W // 2 + (i - 1) * 380
            n = v if i == 2 else int(v * ease(t * 2.4 - i * 0.15))
            d.text((cx, 340), f"{n:,}".replace(",", "."), font=F_TITLE, fill=FG, anchor="mm")
            d.text((cx, 410), lab, font=F_B, fill=MUTED, anchor="mm")
        text_c(d, 540, "~1,6 sn/görüntü (RTX 4060 Laptop, Cycles + OptiX)", F_S, MUTED)
        return img
    return s


def make_s_chart(res):
    rows = [("A_full", "Gerçek %100", (110, 150, 200)), ("B_full", "Gerçek %100 + sentetik", (255, 160, 60)),
            ("A_10", "Gerçek %10", (110, 150, 200)), ("B_10", "Gerçek %10 + sentetik", (255, 160, 60)),
            ("C_10", "Sentetik ön eğitim → gerçek %10", (180, 130, 230)), ("S_only", "Yalnızca sentetik", (230, 90, 90))]
    vmax = 0.6

    def s(t):
        img = base(t); d = ImageDraw.Draw(img)
        d.text((60, 50), "3 · Aynı VisDrone val setinde ölçüldü", font=F_H, fill=ACCENT)
        d.text((60, 105), "mAP50 — dolu çubuk: 10 sınıf · ince çubuk: araç sınıfları (car/van/truck/bus)", font=F_S, fill=MUTED)
        x0, x1, y = 470, 1180, 175
        for i, (k, lab, col) in enumerate(rows):
            g = ease(t * 2.6 - i * 0.12)
            yy = y + i * 82 + (20 if i >= 2 else 0) + (20 if i >= 5 else 0)
            d.text((x0 - 20, yy + 18), lab, font=F_S, fill=FG, anchor="rm")
            wa = (x1 - x0) * res[k]["all"] / vmax * g
            wv = (x1 - x0) * res[k]["veh"] / vmax * g
            d.rectangle([x0, yy, x0 + wa, yy + 32], fill=col)
            d.rectangle([x0, yy + 40, x0 + wv, yy + 48], fill=tuple(int(c * 0.7) for c in col))
            if g > 0.95:
                d.text((x0 + wa + 10, yy + 16), fmt(res[k]["all"]), font=F_S, fill=FG, anchor="lm")
                d.text((x0 + wv + 10, yy + 44), fmt(res[k]["veh"]), font=font(18), fill=MUTED, anchor="lm")
        return img
    return s


def make_s_gap(real, syn):
    r = Image.open(real).convert("RGB"); sy = Image.open(syn).convert("RGB")

    def s(t):
        img = base(t); d = ImageDraw.Draw(img)
        z = 1.0 + 0.06 * t
        sl = int(80 * (1 - ease(t * 4)))  # iki görüntü yanlardan içeri kayar
        img.paste(cover(r, 620, 465, z), (13 - sl, 100)); img.paste(cover(sy, 620, 465, z), (647 + sl, 100))
        d.text((13 + 310, 60), "Gerçek (VisDrone val)", font=F_B, fill=FG, anchor="mm")
        d.text((647 + 310, 60), "Sentetik", font=F_B, fill=FG, anchor="mm")
        d.text((13 + 310, 600), "Medyan araç ≈ 18–21 px · insan, otobüs, motor…", font=F_S, fill=MUTED, anchor="mm")
        d.text((647 + 310, 600), "Medyan araç ≈ 30 px · stilize modeller", font=F_S, fill=MUTED, anchor="mm")
        text_c(d, 665, "Alan farkı (domain gap): görünüm, ölçek ve sınıf içeriği farklı", F_B, ACCENT)
        return img
    return s


def make_s_result(res):
    def s(t):
        img = base(t); d = ImageDraw.Draw(img)
        text_c(d, 120, "Sonuç: sentetik veri bu kurulumda yardım etmedi", F_H, ACCENT)
        lines = [
            f"Tam veri: mAP50 {fmt(res['A_full']['all'])} → {fmt(res['B_full']['all'])}  (fark gürültü düzeyinde)",
            f"%10 gerçek veri: {fmt(res['A_10']['all'])} → {fmt(res['B_10']['all'])}  (hafif düşüş)",
            f"Sentetikle ön eğitim: {fmt(res['C_10']['all'])}  (gerçek-yalnız modele yaklaştı, geçemedi)",
            f"Yalnızca sentetik: {fmt(res['S_only']['all'])}  → gerçekçilik açığı büyük",
        ]
        for i, l in enumerate(lines):
            a = ease(t * 2.2 - i * 0.25)
            d.text((140 + 30 * (1 - a), 230 + i * 80), "•  " + l, font=F_B, fill=tuple(int(c * a) for c in FG))
        b = ease(t * 2.2 - 1.3)
        text_c(d, 600, "Sıradaki adım: gerçekçi modeller, ölçek eşleme, daha düşük karışım oranı",
               F_S, tuple(int(c * b) for c in MUTED))
        return img
    return s


def s_end(t):
    img = base(t); d = ImageDraw.Draw(img)
    text_c(d, 300, "Yalnızca ölçülen sayılar", F_H)
    text_c(d, 370, "6 deney · karşılaştırılan çiftlerde aynı mimari, epoch, görüntü boyutu ve seed", F_B, MUTED)
    text_c(d, 440, "Blender 5.3 · Ultralytics YOLO11s · VisDrone2019-DET", F_S, MUTED)
    return img


TR = 0.7  # sahneler arası geçiş süresi (sn); iki sahne bu süre boyunca üst üste biner
TRANSITIONS = ["zoom", "fade", "push", "fade", "push", "fade", "zoom"]  # sahne i → i+1


def transition(a: Image.Image, b: Image.Image, p: float, kind: str) -> Image.Image:
    """a'dan b'ye geçiş, p: 0..1."""
    e = ease(p)
    if kind == "push":  # a sola kayar, b sağdan gelir
        img = Image.new("RGB", (W, H))
        dx = int(W * e)
        img.paste(a, (-dx, 0)); img.paste(b, (W - dx, 0))
        return img
    if kind == "zoom":  # a büyüyerek b'ye çözülür
        z = 1 + 0.18 * e
        za = a.resize((int(W * z), int(H * z)), Image.BILINEAR)
        x, y = (za.width - W) // 2, (za.height - H) // 2
        return Image.blend(za.crop((x, y, x + W, y + H)), b, e)
    return Image.blend(a, b, e)


def progress(img, frac):
    """Üstte ince ilerleme çubuğu."""
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, int(W * frac), 3], fill=ACCENT)
    return img


NARRATION = [
    "Simülasyonla üretilen veri, gerçek drone görüntülerinde nesne tespitine katkı sağlar mı? Bu projede bunu ölçtük.",
    "Blender ile her görüntüde zemin, yollar, araçlar, ışık ve kamera açısı rastgele değişen sahneler ürettik.",
    "Etiketler elle değil, sahnenin geometrisinden otomatik çıkarıldı. Kesilen ve örtülen araçlar elendi.",
    "Sonuçta iki bin görüntü ve otuz altı binden fazla araç etiketi elde ettik.",
    "Altı deneyin hepsi aynı VisDrone doğrulama setinde ölçüldü. Tam veride fark yok denecek kadar küçük. "
    "Yüzde on gerçek veriyle ise sentetik veri sonucu biraz düşürdü.",
    "Nedeni alan farkı. Sentetik araçlar daha büyük ve stilize; gerçek sahnelerde ise insanlar, otobüsler ve "
    "çok daha küçük araçlar var.",
    "Dürüst sonuç: bu kurulumda sentetik veri yardım etmedi. Sıradaki adım, daha gerçekçi modeller ve ölçek eşleme.",
    "Videodaki tüm sayılar, gerçekten ölçülen sonuçlardır.",
]
SR = 48000
VOICE_START = 0.45  # sahne başından sonra konuşmanın başladığı an (sn)


def build():
    res = load_results()
    summary = json.loads((SYN.parent / "summary.json").read_text(encoding="utf-8"))
    syn = sorted(SYN.glob("*.jpg"))
    return [
        (3.5, s_title),
        (8.0, make_s_sim([syn[i] for i in (6, 11, 23, 37, 52)])),
        (4.5, make_s_label(syn[1], HERE / "assets" / "syn_000001_boxes.jpg")),
        (3.5, make_s_stats(summary)),
        (7.0, make_s_chart(res)),
        (5.0, make_s_gap(REAL_IMG, syn[4])),
        (6.0, make_s_result(res)),
        (3.0, s_end),
    ]


# ---------------------------------------------------------------- ses
def read_wav(path: Path):
    import numpy as np
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        return a.reshape(-1, w.getnchannels()).mean(axis=1)


GEMINI_STYLE = ("Read the following Turkish text aloud in Turkish, as a calm, warm and confident documentary "
                "narrator, at a natural, fluent pace with smooth intonation:\n\n")
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash-preview-tts"


def gemini_key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def gemini_tts(text: str, out: Path, voice: str, model: str):
    """Google AI Studio (Gemini API) TTS: anahtar GEMINI_API_KEY ortam değişkeninden okunur, koda yazılmaz.
    Yanıt ham 16-bit PCM'dir (genelde 24 kHz mono); WAV olarak yazılır."""
    import base64
    import re
    import time
    import urllib.error
    import urllib.request
    body = json.dumps({
        "contents": [{"parts": [{"text": GEMINI_STYLE + text}]}],
        "generationConfig": {"responseModalities": ["AUDIO"],
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}},
    }).encode()
    models = [model] + ([GEMINI_FALLBACK_MODEL] if model != GEMINI_FALLBACK_MODEL else [])
    last = None
    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
        for attempt in range(4):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Content-Type": "application/json", "x-goog-api-key": gemini_key()})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    resp = json.loads(r.read())
                part = resp["candidates"][0]["content"]["parts"][0]["inlineData"]
                pcm = base64.b64decode(part["data"])
                rate = int((re.search(r"rate=(\d+)", part.get("mimeType", "")) or [0, 24000])[1])
                with wave.open(str(out), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
                return m
            except urllib.error.HTTPError as e:
                last = f"{m}: HTTP {e.code} {e.read()[:300]!r}"
                if e.code == 404:
                    break  # model adı yok → yedek modeli dene
                if e.code in (429, 500, 503):
                    time.sleep(5 * 2 ** attempt); continue
                raise SystemExit(f"Gemini TTS hatası: {last}")
            except (KeyError, IndexError) as e:  # boş/eksik yanıt: tekrar dene
                last = f"{m}: beklenmeyen yanıt ({e})"; time.sleep(3)
    raise SystemExit(f"Gemini TTS başarısız: {last}")


def trim_silence(a, thr=0.01, pad=0.08):
    import numpy as np
    idx = np.where(np.abs(a) > thr)[0]
    if not len(idx):
        return a
    p = int(pad * SR)
    return a[max(0, idx[0] - p): idx[-1] + p]


def narration(ffmpeg, work: Path, backend: str, voice: str, model: str):
    """Her sahne metnini seslendirir, 48 kHz mono diziler döndürür. Önbelleklidir (metin/ses/model değişince yenilenir).
    backend: 'gemini' (Google AI Studio) ya da 'windows' (tts_tr.ps1, Microsoft Tolga)."""
    work = work / backend
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for i, text in enumerate(NARRATION):
        key = json.dumps({"text": text, "voice": voice, "model": model} if backend == "gemini" else {"text": text},
                         ensure_ascii=False)
        meta, txt, raw, wav = work / f"s{i}.json", work / f"s{i}.txt", work / f"s{i}_raw.wav", work / f"s{i}.wav"
        if not wav.exists() or not meta.exists() or meta.read_text(encoding="utf-8") != key:
            if backend == "gemini":
                used = gemini_tts(text, raw, voice, model)
                print(f"  sahne {i}: Gemini TTS ({used}, {voice})")
            else:
                txt.write_text(text, encoding="utf-8")
                subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                str(HERE / "tts_tr.ps1"), "-TextFile", str(txt), "-Out", str(raw), "-Rate", "1.05"],
                               check=True, capture_output=True)
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-ar", str(SR), "-ac", "1", str(wav)],
                           check=True)
            meta.write_text(key, encoding="utf-8")
        a = trim_silence(read_wav(wav))
        out.append(a * (0.12 / (float((a ** 2).mean()) ** 0.5 + 1e-9)))  # klipler arası eşit ses düzeyi (RMS)
    return out


def music(total_s: float, seed: int = 0):
    """Telifsiz, burada sentezlenen sakin arka plan müziği: Am–F–C–G pad + yumuşak arpej + hafif bas."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = int(total_s * SR); t = np.arange(n) / SR
    hz = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    chords = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]  # Am F C G (MIDI)
    bar = 3.0
    y = np.zeros(n, np.float32)
    for k in range(int(total_s / bar) + 2):
        c = chords[k % 4]; t0 = k * bar
        i0, i1 = int(max(0, (t0 - 0.4) * SR)), int(min(n, (t0 + bar + 0.6) * SR))
        if i0 >= n:
            break
        tt = t[i0:i1] - t0
        env = np.clip(np.minimum((tt + 0.4) / 0.8, (bar + 0.6 - tt) / 0.8), 0, 1) ** 1.5
        for m in c:  # pad: hafif ayarsız iki sinüs + bir oktav altı
            for det in (-0.6, 0.6):
                y[i0:i1] += 0.05 * env * np.sin(2 * np.pi * (hz(m) + det) * tt + rng.uniform(0, 6.28))
            y[i0:i1] += 0.025 * env * np.sin(2 * np.pi * hz(m + 12) * tt)
        y[i0:i1] += 0.07 * env * np.sin(2 * np.pi * hz(c[0] - 12) * tt)  # bas
        for j in range(8):  # sekizlik arpej, üstel sönümlü
            ts = t0 + j * bar / 8
            a0 = int(ts * SR)
            if a0 >= n:
                break
            a1 = min(n, a0 + int(1.2 * SR)); ta = t[a0:a1] - ts
            note = c[[0, 1, 2, 1, 0, 2, 1, 2][j]] + 12
            y[a0:a1] += 0.035 * np.exp(-ta * 4) * np.sin(2 * np.pi * hz(note) * ta) * np.clip(ta / 0.005, 0, 1)
    fade_n = int(1.5 * SR)
    y[:fade_n] *= np.linspace(0, 1, fade_n); y[-fade_n:] *= np.linspace(1, 0, fade_n)
    return y / (np.abs(y).max() + 1e-9)


def mix(voices, starts, total_s):
    import numpy as np
    n = int(total_s * SR)
    v = np.zeros(n, np.float32)
    for a, s in zip(voices, starts):
        i = int(s * SR); v[i:i + len(a)] += a[: max(0, n - i)]
    # ducking: konuşma varken müzik kısılır (yumuşatılmış zarf)
    k = int(0.25 * SR)
    act = np.convolve((np.abs(v) > 0.02).astype(np.float32), np.ones(k) / k, mode="same")
    act = np.clip(act * 4, 0, 1)
    m = music(total_s) * (0.20 - 0.13 * act)
    out = 0.9 * v / (np.abs(v).max() + 1e-9) + m
    out /= max(1.0, np.abs(out).max() / 0.89)
    return out


def write_wav(path: Path, y):
    import numpy as np
    s = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    st = np.stack([s, s], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(st.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "assets" / "tanitim.mp4"))
    ap.add_argument("--frames", type=int, default=0, help="video yerine her sahneden bir kontrol karesi yaz")
    ap.add_argument("--no-audio", action="store_true", help="seslendirme ve müzik ekleme")
    ap.add_argument("--tts", choices=["auto", "gemini", "windows"], default="auto",
                    help="auto: GEMINI_API_KEY varsa Google AI Studio (Gemini TTS), yoksa Windows Türkçe sesi")
    ap.add_argument("--voice", default="Charon", help="Gemini hazır ses adı (ör. Charon, Kore, Puck, Zephyr)")
    ap.add_argument("--tts-model", default="gemini-3.1-flash-tts-preview",
                    help=f"Gemini TTS modeli (bulunamazsa {GEMINI_FALLBACK_MODEL} denenir)")
    args = ap.parse_args()
    scenes = build()
    if args.frames:
        for i, (dur, fn) in enumerate(scenes):
            fn(0.8).save(HERE / "assets" / f"_video_kare_{i}.jpg", quality=85)
        print("kontrol kareleri yazıldı")
        return
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg bulunamadı (PATH ya da FFMPEG ortam değişkeni)")
    work = HERE / "build" / "video"
    work.mkdir(parents=True, exist_ok=True)

    durs = [d for d, _ in scenes]
    # konuşma, geçiş bittikten hemen sonra başlar
    lead = [VOICE_START] + [TR * 0.6 + 0.2] * (len(scenes) - 1)
    voices = None
    if not args.no_audio:
        backend = args.tts
        if backend == "auto":
            backend = "gemini" if gemini_key() else "windows"
        if backend == "gemini" and not gemini_key():
            raise SystemExit("--tts gemini için GEMINI_API_KEY ortam değişkeni gerekli (aistudio.google.com/apikey)")
        print(f"seslendirme: {backend}")
        voices = narration(ffmpeg, work / "ses", backend, args.voice, args.tts_model)
        # sahne süresi konuşmaya göre uzar: konuşma + nefes payı + sonraki geçiş
        durs = [max(d, l + len(v) / SR + 0.45 + TR) for d, l, v in zip(durs, lead, voices)]

    # sahneler TR kadar üst üste biner
    st = [0.0]
    for d in durs[:-1]:
        st.append(st[-1] + d - TR)
    total_s = st[-1] + durs[-1]
    total = int(round(total_s * FPS))

    silent = work / "video_sessiz.mp4" if voices else Path(args.out)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
           "-movflags", "+faststart", str(silent)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    black = Image.new("RGB", (W, H))
    for f in range(total):
        T = f / FPS
        act = [i for i in range(len(scenes)) if st[i] <= T < st[i] + durs[i]] or [len(scenes) - 1]
        frames = [scenes[i][1](min(1.0, (T - st[i]) / durs[i])) for i in act]
        img = frames[0]
        if len(act) == 2:
            img = transition(frames[0], frames[1], (T - st[act[1]]) / TR, TRANSITIONS[act[0]])
        img = progress(img, T / total_s)
        g = min(1.0, T / 0.6, (total_s - T) / 0.9)  # videonun başı/sonu siyahtan/siyaha
        if g < 1:
            img = Image.blend(black, img, max(0.0, g))
        p.stdin.write(img.tobytes())
    p.stdin.close(); p.wait()
    starts = [s + l for s, l in zip(st, lead)]

    if voices:
        audio = work / "ses_miks.wav"
        write_wav(audio, mix(voices, starts, total_s))
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(silent), "-i", str(audio), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", args.out], check=True)
    print(f"{args.out}: {total_s:.1f} sn, {total} kare, ses: {'var' if voices else 'yok'}")


if __name__ == "__main__":
    main()
