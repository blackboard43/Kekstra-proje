# Kekstra — Az Etiketli Türk Trafik Tabelası Tespiti ve Tanıma

> **Tek cümle:** Türk trafik tabelalarında **etiket sayısı** ile **tanıma başarısı** arasındaki dengeyi ölçerek, FUSED-Net tabanlı az örnekli tespiti dondurulmuş DINOv2 yeniden puanlaması ve resmî tabela şablonlarıyla geliştiriyoruz.

Bu depo, **BİL-028 Görüntü İşleme** dersi (Dr. Öğr. Üyesi Emin Güney) kapsamında yürütülen **Ödev 2** (deneyler ve çalışan prototip) ve **Proje / Tasarım (Makale)** çalışmalarını içerir.

**Takım:** Malik İleri (sorumlu), Sevginur Ankay, Enes Talha Şuekinci, Hatice Kübra Taplamacı. Sakarya Uygulamalı Bilimler Üniversitesi, Bilgisayar Mühendisliği.

- **GitHub Deposu:** https://github.com/blackboard43/Kekstra-proje
- **Demo Videosu (Google Drive):** https://drive.google.com/drive/folders/14WWITndbYaV6D89tPB2-sT10TCINvdiC?usp=sharing

---

## Proje Çerçevesi

| Kalem | Seçim |
|---|---|
| Teknik alan | **20 — Az etiketle öğrenme** |
| Uygulama alanı | **40 — Otonom Araçlar** |
| Temel makale | **FUSED-Net** — arXiv:2409.14852 · PLOS ONE, DOI: `10.1371/journal.pone.0359293` |
| Önerilen yöntem | İki aşamalı hat: **FUSED-Net** (Aşama 1 tespit) → **Dondurulmuş DINOv2** yeniden puanlama + resmî tabela şablonları (Aşama 2) |

---

## Aşamalar ve Teslimler

| Aşama | İçerik | Durum / Konum |
|---|---|---|
| **Ödev 2** | Deney raporu (`.docx`), çalışan Gradio prototipi ve demo videosu | [`faz2/rapor/Odev2_Deney_Raporu.docx`](faz2/rapor/Odev2_Deney_Raporu.docx) · [`faz2/demo/`](faz2/demo/README.md) · [Demo Videosu](https://drive.google.com/drive/folders/14WWITndbYaV6D89tPB2-sT10TCINvdiC?usp=sharing) |
| **Makale** | ScienceDirect / Elsevier (`elsarticle`) formatında LaTeX makale | Türkçe: [`faz2/makale/main_tr.pdf`](faz2/makale/main_tr.pdf) (`main_tr.tex`) · İngilizce: [`faz2/makale/main_en.pdf`](faz2/makale/main_en.pdf) (`main_en.tex`) |

---

## Ana sonuçlar

| AP50 (3 örneklem ortalaması) | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| BDTSD, FUSED-Net (bizim yeniden üretimimiz) | 44,5 | 61,7 | 68,9 | 77,6 |
| BDTSD, Füzyon (FUSED-Net + DINOv2, w=0,5) | 48,2 | 65,4 | 72,8 | 80,4 |
| Türk seti, FUSED-Net | 48,2 | 60,0 | 61,5 | 70,0 |
| Türk seti, Füzyon (FUSED-Net + DINOv2, w=0,5) | 51,7 | 65,9 | 67,9 | 78,0 |

- FUSED-Net'in BDTSD AP@[.5:.95] değerleri makaledekilerle en fazla 2,2 puan farklıdır (27,3 / 43,5 / 48,1 / 54,7).
- Füzyon 24 eşleştirilmiş koşunun tamamında FUSED-Net'i geçmiştir (Türk seti, Wilcoxon p < 0,001).
- Prototip, dizüstü RTX 4050'de görüntü başına 194 ms (DINOv2-B) ve 259 ms (DINOv2-L) sürer.
- Ayrıntılı tablolar ve ablation: [`faz2/README.md`](faz2/README.md).

---

## Kurulum

### Gereksinimler
- Ubuntu Linux ve NVIDIA GPU (sürücü `>= 525`; `nvidia-smi` ile kontrol edilebilir, ayrıca CUDA toolkit kurmak gerekmez)
- Python 3.10+ ve `git`

### Depoyu Klonlama ve Ortam Kurulumu

```bash
git clone https://github.com/blackboard43/Kekstra-proje.git
cd Kekstra-proje/faz2/demo
bash kur.sh
```

`kur.sh` betiği ön kontrolleri yapar, eksik sistem paketlerini, Python sanal ortamını (`.venv`), CUDA 12.4 destekli PyTorch'u ve Detectron2'yi kurar.

### Model Ağırlıkları

Destek kırpıntıları, resmî tabela şablonları ve örnek test görüntüleri `faz2/demo/assets/` içinde yer almaktadır. Boyut sınırı nedeniyle FUSED-Net model ağırlığı repoda tutulmamaktadır:

- `fusednet_turk_10shot_rep0.pth` ve `fusednet_turk_10shot_rep0.yaml` dosyalarını proje Drive klasöründen (`fusednet_proj/turk/models/`) indirip `faz2/demo/assets/models/` içine yerleştirin.

---

## Çalıştırma

### 1. Çalışan Prototip (Gradio Web Arayüzü)

```bash
cd Kekstra-proje/faz2/demo
. .venv/bin/activate
python app.py --assets assets --shot 10 --backbone base
```

Uygulama başlatıldığında tarayıcıdan `http://localhost:7860` adresinden erişilebilir. Makaledeki ana ayar için `--backbone large` parametresi kullanılabilir.

*Arayüz sekmeleri:*
1. **Tespit ve tanıma:** Görüntü yükleyip FUSED-Net, DINOv2 ve birleşik füzyon skorlarını, resmî şablon eşleşmesini ve aşama sürelerini (ms) gösterir.
2. **Yeni sınıf öğret:** 1–5 kırpıntı veya resmî şablon yükleyerek ağı yeniden eğitmeden saniyeler içinde yeni sınıf ekler.
3. **Sonuçlar:** Karşılaştırma ve ablation tablolarını sunar.
4. **Canlı kamera:** Web kamerası akışında tespit yapar, süreyi (ms) ve FPS'i gösterir. Ayrı bir betik olarak da çalışır: `python ../kod/kamera_demo.py`.

Gecikme ölçümü ve duman testi: `python olc.py`. Makaledeki ölçüm sonuçları `sonuclar_demo/OLCUM.md` dosyasındadır.

### 2. Deney ve Değerlendirme Betikleri

Deney kodları [`faz2/kod/`](faz2/kod/) altındadır. Model indirmeden sentetik veriyle hızlı doğrulama (smoke test) için:

```bash
cd Kekstra-proje/faz2/kod
DINO_FAKE=1 python dinov2_recog.py
```

Deney sonuçları ve ayrıntılı tablolar [`faz2/README.md`](faz2/README.md) dosyasında özetlenmiştir.

### 3. Makaleyi Derleme (LaTeX)

```bash
cd Kekstra-proje/faz2/makale
pdflatex main_tr && bibtex main_tr && pdflatex main_tr && pdflatex main_tr
```

İngilizce sürüm için `main_tr` yerine `main_en` kullanılır.

---

## Klasör Yapısı

```text
Kekstra-proje/
├── README.md                       # Proje özeti, kurulum, çalıştırma ve bağlantılar
└── faz2/
    ├── README.md                   # Deney sonuçları ve kod özeti
    ├── rapor/                      # Ödev 2 deney raporu (Odev2_Deney_Raporu.docx)
    ├── kod/                        # Aşama 1–2 deney, veri hazırlama ve değerlendirme kodları
    ├── demo/                       # Gradio prototipi (app.py, kur.sh, assets/)
    └── makale/                     # Elsevier elsarticle makaleleri (main_tr, main_en, refs.bib, figures/, figures_tr/)
```

> Görüntü veri setleri (`data/`) boyut ve lisans nedeniyle `.gitignore` ile repo dışında tutulur. BDTSD ve Türk seti (Roboflow Universe, G. Evlek, CC BY 4.0) kaynakları makalede verilmiştir.


---

## Yapay Zekâ Kullanım Beyanı

Bu projede üretken yapay zekâ araçları literatür taraması desteği, metin düzenleme ve kod iskeleti oluşturma amacıyla kullanılmıştır. Kaynakçadaki tüm yayınlar DOI/arXiv üzerinden doğrulanmıştır.
