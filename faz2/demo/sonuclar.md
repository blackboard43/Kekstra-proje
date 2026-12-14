### Karşılaştırma: BDTSD, AP@[.5:.95] (3 örneklemin ortalaması ± std)

| Örnek sayısı | Makalenin sonucu | Bizim tekrarımız | Geliştirilmiş yöntem (füzyon) |
|---|---|---|---|
| 1 | 26,64 | 27,29 ± 0,76 | 29,71 ± 0,56 |
| 3 | 44,22 | 43,50 ± 1,05 | 46,08 ± 0,55 |
| 5 | 45,94 | 48,13 ± 0,64 | 50,61 ± 0,41 |
| 10 | 54,44 | 54,70 ± 1,09 | 56,54 ± 0,67 |

Füzyon: DINOv2-L, w = 0,5.

### AP50 (3 örneklem)

| Veri seti / yöntem | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| BDTSD, FUSED-Net (tekrar) | 44,5 | 61,7 | 68,9 | 77,6 |
| BDTSD, FUSED-Net kutusu + DINOv2 sınıfı | 27,1 | 40,8 | 51,0 | 68,0 |
| BDTSD, füzyon (önerilen) | **48,2** | **65,4** | **72,8** | **80,4** |
| Türk, FUSED-Net | 48,2 ± 3,6 | 60,0 ± 2,6 | 61,5 ± 2,3 | 70,0 ± 1,4 |
| Türk, FUSED-Net kutusu + DINOv2 sınıfı | 25,6 ± 5,1 | 50,0 ± 6,7 | 58,6 ± 3,5 | 72,7 ± 3,1 |
| Türk, füzyon (önerilen) | **51,7 ± 1,8** | **65,9 ± 3,0** | **67,9 ± 1,9** | **78,0 ± 1,2** |

Türk setindeki 12 eşleştirilmiş koşunun tamamında füzyon FUSED-Net'i geçiyor (Wilcoxon p = 0,0002).

### Ablation: füzyon ağırlığı ve kodlayıcı (Türk seti, AP50)

| Kodlayıcı | w | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Yalnız FUSED-Net | 0 | 48,2 | 60,0 | 61,5 | 70,0 |
| DINOv2-B | 0,25 | 50,0 | 63,8 | 65,6 | 75,2 |
| DINOv2-B | 0,50 | 50,2 | 64,6 | 66,8 | 76,4 |
| DINOv2-B | 0,75 | 48,8 | 64,6 | 67,6 | 77,3 |
| DINOv2-L | 0,50 | 51,7 | 65,9 | 67,9 | 78,0 |
| DINOv2-L | 0,75 | 51,3 | 66,9 | 69,5 | 79,6 |

Ana sonuç olarak önceden sabitlenen w = 0,5 verilir; diğer w değerleri ablation'dır.

### Ablation: doğrulayıcının bileşenleri (Türk test kırpıntıları, top-1 %)

| Yapılandırma | 0 | 1 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Tam (DINOv2-B, 8×8 ızgara, lojistik, şablon + gerçek) | **70,2** | 74,8 | 82,6 | 88,0 | 92,1 |
| Yalnız gerçek kırpıntılar (şablonsuz) | – | 42,5 | 63,1 | 70,3 | 85,2 |
| Ham (çoğaltılmamış) şablonlar | 60,2 | 55,8 | 73,5 | 78,8 | 88,5 |
| Izgara yerine CLS | 49,1 | 53,6 | 58,4 | 62,1 | 70,3 |
| Prototip sınıflandırıcı | 58,9 | 63,4 | 61,3 | 62,7 | 70,5 |
| Yatay çevirme ile | 57,9 | 59,7 | 67,9 | 72,6 | 78,2 |
| DINOv2-S | 63,7 | 71,4 | 79,9 | 86,1 | 91,8 |
| DINOv2-L | 74,8 | 77,1 | 82,0 | 86,0 | 92,6 |
| ImageNet ResNet-50 | 49,3 | 53,2 | 64,3 | 67,0 | 72,3 |

0 = yalnızca resmî tabela şablonları, hiç gerçek örnek yok.

### Prototip hızı (RTX 4050 Laptop, 6 Türk test görüntüsü, medyan)

| Ayar | Aşama 1 | Aşama 2 | Toplam | GPU tepe bellek |
|---|---|---|---|---|
| FUSED-Net 10-shot + DINOv2-B | 161 ms | 33 ms | 194 ms | 1,1 GB |
| FUSED-Net 10-shot + DINOv2-L | 162 ms | 97 ms | 259 ms | 2,1 GB |
