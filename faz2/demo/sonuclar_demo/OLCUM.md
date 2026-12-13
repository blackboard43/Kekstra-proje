# Demo ölçümü

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU (5.6 GB), sürücü 595.71.05
- OS: Ubuntu 22.04.5 LTS | Python 3.10.12 | torch 2.6.0+cu124 (CUDA 12.4) | detectron2 0.6
- Ayar: 10-shot FUSED-Net, füzyon w = 0.5, eşik 0.3, her görüntü 5 tekrar (medyan), 2 ısınma turu hariç

## DINOv2-base

Ortalama: Aşama 1 161.4 ms, Aşama 2 32.8 ms, **toplam 194.2 ms/görüntü** (ort. 4.8 kırpıntı). GPU tepe bellek 1064 MB, kurulum 44.6 s.

| görüntü | boyut | kırpıntı | tespit (eşik üstü) | Aşama 1 ms | Aşama 2 ms | toplam ms |
|---|---|---|---|---|---|---|
| ornek_00273.jpg | 1280x720 | 2 | 2 | 163.1 | 18.5 | 181.6 |
| ornek_01120.jpg | 1280x720 | 2 | 2 | 163.9 | 17.7 | 181.7 |
| ornek_02262.jpg | 1160x720 | 2 | 2 | 168.9 | 18.6 | 187.5 |
| ornek_02283.jpg | 1280x720 | 14 | 2 | 165.7 | 80.3 | 245.9 |
| ornek_02401.jpg | 631x382 | 7 | 3 | 168.8 | 43.0 | 211.8 |
| ornek_02648.jpg | 948x720 | 2 | 2 | 138.0 | 18.6 | 156.6 |

Yeni sınıf testi: 'dur' şablonundan 20 öznitelik, 12.37 s; sınıf sayısı 14 → sıfırlama sonrası 13.

## DINOv2-large

Ortalama: Aşama 1 161.9 ms, Aşama 2 96.6 ms, **toplam 258.5 ms/görüntü** (ort. 4.8 kırpıntı). GPU tepe bellek 2147 MB, kurulum 12.8 s.

| görüntü | boyut | kırpıntı | tespit (eşik üstü) | Aşama 1 ms | Aşama 2 ms | toplam ms |
|---|---|---|---|---|---|---|
| ornek_00273.jpg | 1280x720 | 2 | 2 | 163.2 | 50.7 | 213.9 |
| ornek_01120.jpg | 1280x720 | 2 | 2 | 166.5 | 50.9 | 217.5 |
| ornek_02262.jpg | 1160x720 | 2 | 2 | 166.7 | 50.5 | 217.2 |
| ornek_02283.jpg | 1280x720 | 14 | 2 | 163.8 | 248.1 | 411.9 |
| ornek_02401.jpg | 631x382 | 7 | 2 | 174.0 | 128.4 | 302.4 |
| ornek_02648.jpg | 948x720 | 2 | 2 | 137.1 | 51.0 | 188.0 |

Yeni sınıf testi: 'dur' şablonundan 20 öznitelik, 20.66 s; sınıf sayısı 14 → sıfırlama sonrası 13.
