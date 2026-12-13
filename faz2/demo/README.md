# Demo: az etiketli Türk trafik tabelası tespiti ve tanıma

- **Demo Videosu (Google Drive):** https://drive.google.com/drive/folders/14WWITndbYaV6D89tPB2-sT10TCINvdiC?usp=sharing

Gradio arayüzü. Hat: **FUSED-Net** (Aşama 1, Türk setinde k-shot ince ayarlı) → **dondurulmuş DINOv2** yeniden puanlama
(Aşama 2, füzyon): `skor = s_FUSED-Net^(1-w) · p_DINOv2(sınıf)^w`.

| Sekme | Ne gösterir |
|---|---|
| 1. Tespit ve tanıma | Görüntü yükle → kutular, sınıf, FUSED-Net skoru, DINOv2 olasılığı, birleşik skor, sınıfın resmî şablonu, aşama süreleri (ms). "Yalnız FUSED-Net / Füzyon" ile fark canlı görülür |
| 2. Yeni sınıf öğret | 1–5 kırpıntı ve/veya resmî şablon yükle → tanıyıcı saniyeler içinde güncellenir, ağ yeniden eğitilmez. Yalnız şablon = sıfır atış |
| 3. Sonuçlar | Karşılaştırma ve ablation tabloları (`sonuclar.md`) |

## Kurulum (Ubuntu + NVIDIA GPU)

```bash
git clone https://github.com/blackboard43/Kekstra-proje.git
cd Kekstra-proje/faz2/demo
bash kur.sh            # ön kontrol, eksik apt paketleri, venv, torch (CUDA 12.4), detectron2 (~15 dk toplam)
```

NVIDIA sürücüsü (>= 525) yeterlidir; CUDA toolkit kurmak gerekmez. Kontrol: `nvidia-smi`.

## Varlıklar (`assets/`)

Destek kırpıntıları, şablonlar ve örnek görüntüler repoda (`assets/`, kaynaklar `assets/KAYNAK.md`). Yalnız model ağırlığı repoda yok:
Drive `fusednet_proj/turk/models/` klasöründen `fusednet_turk_10shot_rep0.pth` ve `fusednet_turk_10shot_rep0.yaml` indirilip
`assets/models/` içine konur.

```
assets/
  models/fusednet_turk_10shot_rep0.{pth,yaml}   # Drive'dan (~480 MB)
  destek/<sinif>/*.jpg                          # destek havuzu kırpıntıları
  templates/<sinif>/*.png                       # resmî şablonlar
  ornekler/*.jpg                                # örnek test görüntüleri
```

## Çalıştırma

```bash
. .venv/bin/activate
python app.py --assets assets --shot 10 --backbone base   # http://localhost:7860
```

İlk açılışta DINOv2 iner ve destek öznitelikleri hesaplanıp `assets/destek_oznitelik_*.npz` olarak önbelleğe alınır (~30 sn);
sonraki açılışlar hızlıdır. Arayüz her görüntü için Aşama 1 ve Aşama 2 sürelerini (ms) gösterir; makaledeki uçtan uca gecikme buradan alınır.
`--backbone large` makaledeki ana ayardır (DINOv2-L, ~1,2 GB ek bellek).

`kod/` klasörü (`dinov2_recog.py`) demonun yanında olmalıdır (depo yapısı korunmalı).
