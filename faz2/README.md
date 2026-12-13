# Ödev 2 ve makale: deneyler, prototip, sonuçlar

Bu klasör Ödev 2 (deneyler ve çalışan prototip) ile makalenin tüm kodunu ve sonuçlarını içerir.
Kurulum ve çalıştırma adımları kök [`README.md`](../README.md) dosyasındadır.

| Klasör | İçerik |
|---|---|
| [`kod/`](kod/) | Veri hazırlama, DINOv2 doğrulayıcı, uçtan uca değerlendirme |
| [`demo/`](demo/) | Gradio prototipi, kurulum betiği, gecikme ölçümü |
| [`makale/`](makale/) | Türkçe ve İngilizce makale (LaTeX + PDF), şekil üretim betikleri |
| [`rapor/`](rapor/) | Ödev 2 deney raporu (.docx) |

## Sonuçlar

### FUSED-Net yeniden üretimi — BDTSD, `bdtsd_val`, L4, 3 tohum (ort ± std)

Makale AP@[.5:.95] raporluyor (bizim AP sütunu makaleyle örtüşüyor).

| shot | AP | AP50 | makale (AP) |
|---|---|---|---|
| 1 | 27.29 ± 0.76 | 44.46 ± 1.42 | 26.64 |
| 3 | 43.50 ± 1.05 | 61.67 ± 1.09 | 44.22 |
| 5 | 48.13 ± 0.64 | 68.89 ± 1.15 | 45.94 |
| 10 | 54.70 ± 1.09 | 77.58 ± 0.62 | 54.44 |

MAX_ITER: 1-shot 1500, 3/5-shot 2500, 10-shot 3000. 12 koşu yaklaşık 12,5 saat sürdü (Google Colab, NVIDIA L4).

### Uçtan uca hat — BDTSD `bdtsd_val`, AP50, 3 tohum ortalaması

`kontrol` (FUSED-Net json'unu bizim kodla yeniden ölçme) 12 koşunun hepsinde FUSED-Net'in kendi AP'sini birebir verdi.

| yöntem | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| FUSED-Net | 44.5 | 61.7 | 68.9 | 77.6 |
| FN kutusu + DINOv2 sınıfı | 27.1 | 40.8 | 51.0 | 68.0 |
| FN kutusu + DINOv2 top-2 | 31.6 | 49.1 | 56.8 | 73.0 |
| GT kutusu + DINOv2 (sınıflandırma tavanı) | 24.9 | 43.0 | 59.0 | 75.8 |
| Grounding DINO + DINOv2 (+ arka plan sınıfı) | 18.5 | 28.6 | 43.0 | 59.4 |
| **Füzyon** base, w = 0.5 | 47.8 | 64.6 | 71.7 | 80.0 |
| **Füzyon** large, w = 0.5 | 48.2 | 65.4 | 72.8 | 80.4 |
| **Füzyon** large, w = 0.75 | **50.6** | **65.0** | **73.1** | **80.7** |

Füzyon: FUSED-Net kutu ve sınıfı korunur, skor = s<sup>1−w</sup> · p<sub>DINOv2</sub>(sınıf)<sup>w</sup> (`--keep-cls --fuse`).
Tüm w / shot / tohum kombinasyonlarında eşleştirilmiş fark pozitiftir. w test setinde tarandığı için makalede ana sonuç olarak önceden sabitlenen w = 0.5 verilir; diğer w değerleri ablation'dır.

Gözlem: Aşama 1 darboğaz değil (FUSED-Net sınıfsız AP50 83–89); DINOv2 tek başına sınıflandırıcı olarak FUSED-Net'in gerisinde,
ama yeniden puanlayıcı olarak tutarlı kazanç veriyor. Grounding DINO BDTSD'de zayıf (sınıfsız AP50 39).

### DINOv2 tanıma (Aşama 2) — BDTSD GT kutuları, 277 kırpıntı, FUSED-Net ile aynı k-shot bölmesi

Top-1 (%), 1 / 3 / 5 / 10-shot:

| yapılandırma | 1 | 3 | 5 | 10 | ms/kırpıntı |
|---|---|---|---|---|---|
| **temel** (base, grid8, lojistik) | 35.7 | 55.6 | 63.9 | 78.7 | 5.0 |
| CLS özniteliği | 27.4 | 46.2 | 56.3 | 69.3 | |
| prototip sınıflandırıcı | 36.5 | 52.7 | 60.7 | 70.4 | |
| small omurga | 33.6 | 44.8 | 55.6 | 72.9 | 3.1 |
| large omurga | 37.9 | 59.2 | 64.6 | 79.8 | 15 |
| yatay çevirme | 35.0 | 53.4 | 63.5 | 77.3 | |

### Türk seti (13 sınıf, dHash grup bölmesi), `turk_test`, 3 tohum

Test 1.916 görüntü / 2.455 kutu, destek havuzu 804 / 1.057. AP50 (ort ± std):

| yöntem | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| FUSED-Net | 48.2 ± 3.6 | 60.0 ± 2.6 | 61.5 ± 2.3 | 70.0 ± 1.4 |
| FN kutusu + DINOv2 sınıfı | 25.6 ± 5.1 | 50.0 ± 6.7 | 58.6 ± 3.5 | 72.7 ± 3.1 |
| FN kutusu + DINOv2 top-2 | 32.0 ± 3.5 | 57.3 ± 4.8 | 64.8 ± 1.7 | 78.1 ± 2.7 |
| **Füzyon** large, w = 0.5 | **51.7 ± 1.8** | **65.9 ± 3.0** | **67.9 ± 1.9** | 78.0 ± 1.2 |

12/12 tohum-shot çiftinde pozitif (Wilcoxon p = 2.4e-4). En büyük kazanç ayna sınıflarında (sola dönülmez +18, ileri veya sola +24 AP, 10-shot).

Kırpıntı tanıma (2.330 test kırpıntısı, top-1 %, 0/1/3/5/10 gerçek örnek): tam yapılandırma (şablon + gerçek) 70.2 / 74.8 / 82.6 / 88.0 / 92.1,
yalnız gerçek – / 42.5 / 63.1 / 70.3 / 85.2. Ayrıntı: makale Tablo 4.

## Kod (`kod/`)

| dosya | ne yapar |
|---|---|
| [`dinov2_recog.py`](kod/dinov2_recog.py) | Aşama 2: dondurulmuş DINOv2 ile k-shot / şablonla tanıma, 6 ablation (`ablate`), sınıf bazlı Wilcoxon (`compare`) |
| [`uctan_uca.py`](kod/uctan_uca.py) | Aşama 1 (GT / FUSED-Net json / Grounding DINO) + Aşama 2 → COCO AP. `--keep-cls` kontrol, `--keep-cls --fuse w` füzyon |
| [`sablon_katalogu.py`](kod/sablon_katalogu.py) | Wikimedia Commons'tan 23 Türk tabela şablonu (CC BY-SA 4.0) + `catalog.csv` + ayna çiftleri |
| [`turk_tam_coco.py`](kod/turk_tam_coco.py) | Roboflow Türk setini COCO'ya çevirir, dHash grup bölmesi ile tohum başına k-shot destek dosyaları |
| [`turk_kirpinti_hazirla.py`](kod/turk_kirpinti_hazirla.py) | Türk kırpıntıları → COCO + sınıf → şablon eşlemesi |
| [`bdtsd_kucult.py`](kod/bdtsd_kucult.py) | BDTSD'yi kısa kenar 800 / uzun 1333'e önceden küçültür, COCO kutularını ölçekler (veri yükleme darboğazı; duman testinde AP değişmedi) |
| [`kamera_demo.py`](kod/kamera_demo.py) | Web kamerası akışında FUSED-Net + DINOv2 tespiti (Gradio) |

Test: `DINO_FAKE=1` ile model indirmeden sentetik veride çalışır.

## Demo ve makale

- [`demo/`](demo/): Gradio prototipi (FUSED-Net + DINOv2 füzyonu, yeni sınıf ekleme). Kurulum ve çalıştırma: [`demo/README.md`](demo/README.md) · **Demo Videosu:** https://drive.google.com/drive/folders/14WWITndbYaV6D89tPB2-sT10TCINvdiC?usp=sharing.
- [`makale/`](makale/): elsarticle makalesi, iki sürüm: Türkçe [`main_tr.pdf`](makale/main_tr.pdf) (`main_tr.tex`, şekiller `figures_tr/`) ve İngilizce [`main_en.pdf`](makale/main_en.pdf) (`main_en.tex`, `figures/`); ortak kaynakça `refs.bib`. Derleme: `pdflatex main_tr && bibtex main_tr && pdflatex main_tr && pdflatex main_tr` (aynısı `main_en` için).
