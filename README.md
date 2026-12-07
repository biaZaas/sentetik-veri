# Sentetik Drone Verisi ile YOLO Eğitimi: Simülasyon Gerçek Veriye Katkı Sağlar mı?

Blender'da (bpy) **tepeden/eğik drone görünümünde araç sahneleri** üretip **otomatik YOLO etiketi** çıkaran bir veri üretim hattı ve bu sentetik verinin [drone-yolo](https://github.com/biaZaas/drone-yolo) projesindeki VisDrone modeline etkisini ölçen kontrollü deneyler.

Soru: *Gerçek VisDrone verisine sentetik araç görüntüleri eklemek, aynı VisDrone val setinde tespit başarısını artırır mı?* Özellikle **az gerçek veri** (%10) durumunda.

![Sentetik örnekler ve otomatik etiketler](assets/synthetic_grid.jpg)

> Üretilen 2000 görüntüden ilk 6'sı, otomatik çıkarılan etiket kutuları çizilmiş halde (sarı `car`, mavi `van`, kırmızı `truck`). Tek tek görüntüler: `assets/syn_00000*_boxes.jpg`.

🎬 **Tanıtım videosu (~1 dk, Türkçe seslendirmeli):** [`assets/tanitim.mp4`](assets/tanitim.mp4). `make_video.py` ile üretilir; sahneler arası zoom/çözülme/itme geçişleri vardır. Seslendirme, `GEMINI_API_KEY` tanımlıysa Google AI Studio'nun Gemini TTS modeliyle, değilse Windows'un Türkçe TTS sesiyle (`tts_tr.ps1`) yapılır, arka plan müziği betiğin içinde sentezlenir (telifsiz); videodaki tüm sayılar `results/*/metrics.json` ve `summary.json`'dan okunur. Karşılaştırma sahnesindeki gerçek kare VisDrone2019-DET val'den alınmıştır.

> **Kısa sonuç (ölçülen):** Bu kurulumda sentetik veri VisDrone val başarısını **artırmadı**. Tam veride fark gürültü düzeyinde: mAP50 0,373 → 0,367 (10 sınıf), araç mAP50 0,519 → 0,521. Az veride (%10) gerçek+sentetik karışımı hafifçe **düşürdü**; 3 seed ortalamasıyla 0,275 ± 0,002 → 0,265 ± 0,0004 (10 sınıf mAP50), araç mAP50 0,400 → 0,388. Üç seed'in hepsinde B_10, A_10'un altında kaldı, yani düşüş eğitim rastgeleliğinden büyük. Sentetikle ön eğitip gerçek %10 ile ince ayar yapmak (C_10) yalnızca gerçek %10 ile eğitilen modele (A_10) yaklaştı ama geçemedi: 0,268 (10 sınıf), araç mAP50 0,401. Yalnızca sentetikle eğitilen model VisDrone'da mAP50 0,035 aldı. Bu, alan farkının (domain gap) büyük olduğunu gösteriyor. Ayrıntılar ve olası nedenler [3. bölümde](#3-sonuçlar-ölçülen).

## 1. Sentetik veri üretimi

### Simülatör ve sahne kurgusu
Blender 5.3 (taşınabilir sürüm, arka planda GUI'siz) + Cycles yol izleyici (GPU/OptiX, 32 örnek + OptiX gürültü giderici, AgX renk dönüşümü). Her görüntü için sahne sıfırdan rastgele kurulur (`blender_render.py`):

| Bileşen | Rastgeleleştirme |
|---|---|
| Zemin | asfalt / çim / beton / toprak; dünya koordinatlı iki ölçekli gürültü dokusu, renk ±%25 |
| Yollar | 1–3 yol (kesişen), şerit genişliği 3,2–3,8 m, şerit çizgileri |
| Araçlar | yollarda 4–40 araç (şeride hizalı, ±3° sapma) + 0–3 otopark kümesi (1–3 sıra × 3–10 araç) |
| Araç rengi | her örnekte rastgele ton/doygunluk/parlaklık (Object Info → Random) |
| Engeller | 0–12 bina (4–30 m yükseklik), 0–40 ağaç (araç alanlarına çakışmayacak şekilde) |
| Işık | güneş yüksekliği 20–85°, yön 0–360°, güç 1,5–4,5; gökyüzü 0,05–0,25; pozlama −0,9…+0,1 |
| Kamera | irtifa 25–110 m, eğim 0–45° (yarısı 0–10°, yarısı 10–45°), yön 0–360°, odak 18–35 mm; 1280×960 |

### Otomatik etiketleme
Etiketler render'dan değil, **sahne geometrisinden** çıkarılır, yani elle etiket yoktur:
1. Her aracın 3B köşe noktaları kamera düzlemine izdüşürülür → sıkı 2B kutu.
2. **Kesilme filtresi:** kutunun görüntü içinde kalan alanı < %40 ise atılır (2182 kutu).
3. **Örtülme filtresi:** aracın noktalarından kameraya ışın atılır (ray cast); görünen oran < %30 ise atılır (86 kutu; bina/ağaç altında kalanlar).
4. 4 px'ten küçük kutular atılır.

Çıktı: `images/*.jpg`, `labels/*.txt` (YOLO formatı) ve her görüntü için sahne parametrelerini tutan `meta/*.json`.

### Üretilen veri (ölçülen)
| | Değer |
|---|---|
| Görüntü | 2000 (1'i boş) |
| Kutu | 36.253 → `car` 30.212, `van` 4.281, `truck` 1.760 |
| Görüntü başına araç | 18,1 (VisDrone train: 29,1) |
| Medyan kamera irtifası / eğimi | 68,2 m / 10,6° |
| Medyan araç boyutu, 640 px girişte √(alan) | **29,8 px** (VisDrone train 18,3 px, val 21,1 px) |
| Üretim süresi | 54,4 dk toplam (~1,6 sn/görüntü, RTX 4060 Laptop) |

### Sınıf eşlemesi
Sentetik veri VisDrone'un 10 sınıflı etiket uzayını kullanır, ama yalnızca araç sınıflarını içerir:

| VisDrone sınıfı (id) | Sentetikte | Kaynak modeller |
|---|---|---|
| `car` (3) | var | sedan, hatchback, station, SUV, gerçekçi konsept otomobil, taksi, polis |
| `van` (4) | var | van, kapalı kasa teslimat, ambulans |
| `truck` (5) | var | kamyon, açık kasa kamyon, açık kasa teslimat, çöp kamyonu, itfaiye |
| `bus` (8) | **yok** | uygun lisanslı otobüs modeli bulunamadı |
| `pedestrian, people, bicycle, tricycle, awning-tricycle, motor` | **yok** | insan/iki-üç teker modeli yok |

Pikap (`pickup.glb`) VisDrone'da `car` mı `truck` mı olduğu belirsiz olduğu için **kullanılmadı**. Yarış arabası, go-kart, traktör gibi VisDrone'da karşılığı olmayan modeller de dışarıda bırakıldı.

Bu yüzden sonuçlar iki düzeyde raporlanır: **10 sınıfın tamamı** ve **araç sınıfları** (car/van/truck/bus ortalaması; ayrıca sentetikte olan car/van/truck ortalaması).

### 3B model lisansları
| Model(ler) | Kaynak | Lisans |
|---|---|---|
| `sedan.glb`, `suv.glb`, `pickup.glb` | Quaternius, [Poly Pizza](https://poly.pizza) | Public domain (CC0) |
| `hatchback.glb`, `station.glb` | Kay, [Poly Pizza](https://poly.pizza) | Public domain (CC0) |
| `realistic.glb` | "Car Concept", Eric Chadwick, © 2024 Darmstadt Graphics Group GmbH, [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) | CC BY 4.0 |
| Car Kit 3.1 (sedan, sedan-sports, suv, suv-luxury, hatchback-sports, taxi, police, van, delivery, delivery-flat, ambulance, truck, truck-flat, garbage-truck, firetruck) | [Kenney](https://kenney.nl/assets/car-kit) | CC0 |

`.glb` dosyaları depoya dahil değildir (`assets3d/` ignore edilir); yukarıdaki kaynaklardan indirilip `assets3d/public_models/` ve `assets3d/kenney/` altına konur. Model listesi, sınıf ve gerçek boy (metre) bilgisi `vehicle_catalog.py` içindedir. Modeller yüklenirken gerçek uzunluğa ölçeklenir.

## 2. Deney tasarımı

drone-yolo projesinin eğitim/değerlendirme kodu (`train.train_and_evaluate`) ve VisDrone verisi aynen yeniden kullanıldı; drone-yolo'nun kendi sonuçlarına dokunulmadı.

**Tüm deneylerde sabit:** `yolo11s` COCO ağırlıkları (C_10 hariç), 640 px, batch 16, seed 0 (A_10 ve B_10 ayrıca seed 1 ve 2 ile tekrarlandı), optimizer `auto`, Ultralytics varsayılan veri artırma, erken durdurma kapalı (`patience=1000`). **Hepsi aynı VisDrone2019-DET val setinde (548 görüntü, 10 sınıf) ayrı bir son değerlendirmeyle ölçüldü.**

| Deney | Eğitim verisi | Epoch |
|---|---|---|
| A_full | VisDrone train %100 (6471 görüntü) | 30 |
| B_full | VisDrone train %100 + sentetik 2000 | 30 |
| A_10 | VisDrone train %10 (647 görüntü, seed 0 ile seçilen sabit alt küme) | 50 |
| B_10 | VisDrone train %10 + sentetik 2000 | 50 |
| S_only | yalnızca sentetik 2000 (tanılama: alan farkı) | 50 |
| C_10 | S_only'nin en iyi ağırlıklarından başla → VisDrone train %10 ile ince ayar | 50 |

**Bütçe notları (dürüstçe):**
- Tam veri deneyleri donanım/süre nedeniyle 30 epoch'a kısaltıldı (drone-yolo'daki ana model 50 epoch). A_full ve B_full aynı epoch sayısını kullanır, yani karşılaştırma kendi içinde adildir. Ancak A_full, drone-yolo'nun 50 epoch'luk sonucuyla doğrudan karşılaştırılmamalıdır.
- "Aynı epoch" eşit **adım** demek değildir: B deneylerinde her epoch'ta sentetik görüntüler de görüldüğü için toplam güncelleme sayısı daha fazladır (B_10'da epoch başına ~4 kat). Yani B, A'ya göre *daha fazla* hesaplama aldı. Bu, sentetik verinin aleyhine değil lehine bir dengesizliktir.
- Dataloader işçisi 0 (Windows'ta 2 işçiyle `A_10` 31. epoch'ta sayfa dosyası tükenmesi, hata 1455, ile çöktü; tüm deneyler 0 işçiyle baştan koşuldu). Bu yalnızca süreyi etkiler, sonucu etkilemez.

## 3. Sonuçlar (ölçülen)

Tüm sayılar VisDrone2019-DET **val** (548 görüntü) üzerinde, eğitim bittikten sonra `best.pt` ile yapılan ayrı değerlendirmeden alınmıştır (`results/<deney>/metrics.json`; tablo `compare.py` ile `results/comparison.md`'ye üretilir). "Araç" = car, van, truck, bus sınıf mAP'lerinin ortalaması.

| Deney | Eğitim verisi | Epoch | Süre (dk) | mAP50 (10 sınıf) | mAP50-95 (10 sınıf) | mAP50 (araç: car/van/truck/bus) | mAP50-95 (araç) | mAP50 (car/van/truck) |
|---|---|---|---|---|---|---|---|---|
| A_full | Gerçek %100 | 30 | 80,5 | **0,373** | **0,217** | 0,519 | 0,358 | **0,524** |
| B_full | Gerçek %100 + sentetik | 30 | 107,0 | 0,367 | 0,215 | **0,521** | **0,359** | 0,521 |
| A_10 | Gerçek %10 | 50 | 18,8 | **0,274** | **0,155** | **0,406** | **0,269** | 0,420 |
| B_10 | Gerçek %10 + sentetik | 50 | 54,8 | 0,265 | 0,149 | 0,388 | 0,258 | 0,413 |
| C_10 | Sentetikle ön eğitim → gerçek %10 ince ayar | 50 | 21,2 | 0,268 | 0,153 | 0,401 | **0,269** | **0,421** |
| S_only | Yalnızca sentetik | 50 | 41,7 | 0,035 | 0,022 | 0,089 | 0,056 | 0,118 |

Sınıf bazında mAP50 (araç sınıfları):

| Deney | car | van | truck | bus |
|---|---|---|---|---|
| A_full | 0,773 | 0,428 | 0,370 | 0,506 |
| B_full | 0,771 | 0,429 | 0,363 | 0,523 |
| A_10 | 0,707 | 0,310 | 0,242 | 0,364 |
| B_10 | 0,699 | 0,305 | 0,235 | 0,312 |
| C_10 | 0,712 | 0,323 | 0,229 | 0,339 |
| S_only | 0,321 | 0,019 | 0,014 | 0,000 |

### Seed tekrarları: A_10 ve B_10 (3 seed)

Yukarıdaki tablo tek koşudan (seed 0). Az veri farkının eğitim rastgeleliğinden mi geldiğini görmek için A_10 ve B_10 seed 1 ve 2 ile tekrar koşuldu. **Seed yalnızca eğitim rastgeleliğini** (ağırlık başlatma, veri artırma, veri sırası) değiştirir; %10'luk gerçek alt küme her koşuda seed 0 ile seçilen aynı 647 görüntüdür. Diğer tüm ayarlar aynı (50 epoch, 640 px, batch 16, 0 işçi). Değerler `results/<deney>_seed<N>/metrics.json`; tablo `compare.py` ile `results/seeds.md`'ye üretilir.

| Metrik | A_10: gerçek %10 (n=3) | B_10: gerçek %10 + sentetik (n=3) | Fark (B − A) |
|---|---|---|---|
| mAP50 (10 sınıf) | **0,275 ± 0,002** | 0,265 ± 0,0004 | −0,011 |
| mAP50-95 (10 sınıf) | **0,154 ± 0,001** | 0,149 ± 0,0004 | −0,005 |
| mAP50 (araç) | **0,400 ± 0,005** | 0,388 ± 0,002 | −0,012 |
| mAP50-95 (araç) | **0,264 ± 0,005** | 0,258 ± 0,001 | −0,006 |
| car mAP50 | **0,707 ± 0,001** | 0,702 ± 0,002 | −0,005 |
| van mAP50 | **0,309 ± 0,002** | 0,302 ± 0,003 | −0,007 |
| truck mAP50 | **0,234 ± 0,007** | 0,227 ± 0,007 | −0,008 |
| bus mAP50 | **0,349 ± 0,013** | 0,321 ± 0,011 | −0,028 |

Ortalama ± örneklem standart sapması (n−1). Seed başına 10 sınıf mAP50: A_10 0,274 / 0,277 / 0,276, B_10 0,265 / 0,265 / 0,265.

- **Düşüş seed gürültüsünden büyük:** 10 sınıf mAP50'de en kötü A_10 koşusu (0,274), en iyi B_10 koşusundan (0,265) yüksek. Araç mAP50'de de aynı: en düşük A_10 0,396, en yüksek B_10 0,390. Fark (−0,011), A_10'un seed'ler arası standart sapmasının (0,0017) yaklaşık 6 katı. Yani "sentetik veri az veride hafifçe zarar verdi" sonucu tek seed'in şansı değil. Yine de yalnızca 3 seed var ve tüm koşular aynı gerçek alt kümeyi kullanıyor; farklı bir %10 alt küme ile fark değişebilir (ölçülmedi).
- **Tek seed'deki fark abartılıydı:** seed 0'da araç mAP50 farkı −0,018, otobüs farkı −0,052 idi. 3 seed ortalamasında bunlar −0,012 ve −0,028'e iniyor. A_10'un seed 0 koşusu (araç 0,406) diğer iki seed'den (0,396, 0,397) şanslı çıkmış.
- **En oynak sınıf otobüs** (std ≈ 0,01): val'de az örneği olan sınıflarda tek koşuya güvenmek yanıltıcı.

Kapsam dışı (tekrar edilmedi): A_full/B_full (her biri 80–107 dk) ve C_10 tek seed'le kaldı; onların ±0,01'lik farkları hâlâ gürültü sayılmalı.

### Yorum
- **Tam veri (A_full vs B_full):** 10 sınıf mAP50'de −0,006, araç ortalamasında +0,002. Tek seed ile bu büyüklükteki farklar ölçüm gürültüsü içinde kalır; "sentetik veri tam veride etkisiz" demek daha doğrudur. Otobüsteki +0,017'lik artış da sentetik veride otobüs **olmadığı** için sentetik veriye bağlanamaz.
- **Az veri (A_10 vs B_10):** Tüm metriklerde küçük ama tutarlı düşüş; 3 seed ortalamasıyla 10 sınıf mAP50 −0,011, araç mAP50 −0,012 (yukarıdaki bölüm). En büyük düşüş otobüste (3 seed ortalaması −0,028): sentetik görüntülerde otobüs yok, bu yüzden model sentetikte otobüsü hep "arka plan" olarak öğreniyor.
- **Ön eğitim (C_10):** Gerçek %10'a karışım yerine sıralı kullanım daha iyi (B_10'dan yüksek), ama A_10'u geçmiyor. car ve van'da küçük artış (+0,005, +0,013), truck ve bus'ta düşüş. Eğitim eğrisinde C_10 1. epoch'ta A_10'un gerisinde başlıyor (mAP50 0,056 vs 0,091), 50. epoch'ta yetişiyor. Yani sentetik ön eğitim, COCO ağırlıklarından daha iyi bir başlangıç noktası sağlamadı.
- **Yalnızca sentetik (S_only):** car'da mAP50 0,321, yani gerçek araçları bir ölçüde buluyor; van/truck neredeyse sıfır. Sentetik model VisDrone'un car/van/truck sınırını öğrenemiyor (Kenney modelleri stilize, gerçek van/kamyon görünümünden uzak).

### Neden işe yaramadı? (olası nedenler)
1. **Görünüm (doku/malzeme) farkı:** Modellerin çoğu düşük poligonlu, stilize (Kenney, Quaternius). Gerçek araçlardaki yansıma, cam, detay ve sensör gürültüsü yok. S_only'nin car dışındaki sınıflarda sıfıra yakın olması bunu destekliyor.
2. **Ölçek farkı:** 640 px girişte medyan araç boyutu sentetikte 29,8 px, VisDrone'da 18,3–21,1 px. Sentetik kutular daha büyük ve daha kare. VisDrone'un zorluğu küçük nesnelerde.
3. **Sahne yoğunluğu ve içerik:** Sentetikte görüntü başına 18 araç var, VisDrone'da 29. İnsan, bisiklet, motosiklet, üç teker, otobüs, gerçek bina dokusu, gölge/gece sahneleri yok. Sentetik görüntülerde bu sınıfların tamamı "arka plan" olarak etiketli. Karışık eğitimde bu, gerçek görüntülerdeki aynı nesnelerle çelişen negatif sinyal üretiyor.
4. **Oran:** %10 senaryoda 647 gerçek görüntüye 2000 sentetik eklendi (sentetik ≈ %76). Gradyanların çoğu sentetik dağılımdan geldi. Daha düşük karışım oranı (ör. %20–30) ya da sentetik görüntülerin örnekleme ağırlığının düşürülmesi denenmedi.
5. **Seed sayısı:** A_10 ve B_10 üç seed'le koşuldu ve fark seed gürültüsünden büyük çıktı. A_full, B_full, C_10 ve S_only tek seed'le (seed 0) kaldı; tam veri deneyleri arasındaki ±0,01'lik farkları anlamlı saymak için onlar da birkaç seed'le tekrarlanmalı.

### Neler denenebilir (ölçülmedi)
- Gerçekçi (PBR) araç modelleri ve gerçek doku/fotoğraf tabanlı zemin (ör. ortofoto üzerine render), kamera gürültüsü/bulanıklık/JPEG artefaktı.
- Ölçeği VisDrone dağılımına eşlemek (daha yüksek irtifa, daha geniş açı), yoğunluğu artırmak.
- Sentetik görüntülerde yalnızca araç sınıflarının kaybını hesaplamak (diğer sınıfları "bilinmiyor" saymak) ya da karışım oranını düşürmek.
- Domain randomization'ı genişletmek veya stil aktarımıyla (ör. CycleGAN) sentetik görüntüleri gerçeğe yaklaştırmak.

### Not: C_10'un yeniden koşulması
C_10'un ilk denemesi 8. epoch'ta CUDA "device-side assert" hatasıyla çöktü (7. epoch'ta `box_loss` 0'a düşmüştü; sayısal bir kararsızlık). Aynı ayarlarla sıfırdan tekrar koşuldu ve sorunsuz tamamlandı; tabloda yalnızca tamamlanan koşu var. Çöken koşunun kayıtları yerelde `runs/C_10_crash1/` altında tutuldu.

## 4. Nasıl çalıştırılır

drone-yolo projesinin sanal ortamı ve VisDrone verisi hazır olmalı (bkz. [drone-yolo](https://github.com/biaZaas/drone-yolo); bu reponun yanına `drone-yolo` adıyla klonlanmalı). Blender 5.3 taşınabilir sürümü `tools/blender-5.3.0-windows-x64/` altına açılır (ya da `BLENDER` ortam değişkeni ile yol verilir).

```powershell
# 1) Sentetik veri (2000 görüntü, ~55 dk; yarıda kalırsa kaldığı yerden sürer)
..\drone-yolo\.venv\Scripts\python.exe generate.py --n 2000
..\drone-yolo\.venv\Scripts\python.exe generate.py --preview      # assets/ altına kutulu örnekler

# 2) Deneyler (sonucu olanlar atlanır; C_10 için önce S_only gerekir)
..\drone-yolo\.venv\Scripts\python.exe run_experiments.py --only A_10 B_10 S_only C_10 A_full B_full --workers 0

# 3) Seed tekrarları (results/A_10_seed1 ... B_10_seed2; aynı %10 alt küme)
..\drone-yolo\.venv\Scripts\python.exe run_experiments.py --only A_10 B_10 --seed 1 --workers 0
..\drone-yolo\.venv\Scripts\python.exe run_experiments.py --only A_10 B_10 --seed 2 --workers 0

# 4) Karşılaştırma tabloları -> results/comparison.md ve results/seeds.md
..\drone-yolo\.venv\Scripts\python.exe compare.py
```

Ortam değişkenleri: `DRONE_YOLO` (drone-yolo klasörü, varsayılan `../drone-yolo`), `VISDRONE_ROOT` (veri kökü), `BLENDER`.

| Dosya | Görev |
|---|---|
| `blender_render.py` | Blender içinde çalışır: sahne kurar, render alır, etiketleri çıkarır |
| `vehicle_catalog.py` | 3B model listesi, sınıf eşlemesi, gerçek boylar |
| `generate.py` | Blender'ı 100'lük parçalarla çağırır, özet ve önizleme üretir |
| `run_experiments.py` | A/B/C/S deneylerini drone-yolo eğitim koduyla koşar |
| `compare.py` | `results/*/metrics.json` → `results/comparison.md`; seed tekrarları varsa ortalama ± std → `results/seeds.md` |
| `make_video.py` | Tanıtım videosu `assets/tanitim.mp4` (PIL + ffmpeg, seslendirme + müzik) |
| `tts_tr.ps1` | Türkçe metni Windows OneCore sesiyle WAV'a çevirir |

## Donanım
Windows 11, AMD Ryzen 7 7840HS, NVIDIA RTX 4060 Laptop (8 GB), 15 GB RAM; Python 3.12, PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4.226, Blender 5.3. Ayrıntılar her deneyin `results/<deney>/metrics.json` dosyasında.
