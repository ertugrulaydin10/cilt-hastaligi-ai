# Gerçek Dünya Dayanıklılığı ve Kalite Kontrol Stratejisi (Real-World Adaptation)

Projenin temel amacı, sınıflandırma başarı oranlarını laboratuvar/test ortamında yükseltmek değil, son kullanıcıya "güvenilir bir ön değerlendirme" sunmaktır. Model, kontrollü test verisinde (In-domain) umut verici sonuçlar gösterse de, mobil kamera ve internetteki değişkenlik (Real-world style) nedeniyle hatalı tahminler üretebilir. Bu, domain shift olarak bilinen bir durumdur ve beklenen bir kısıttır.

## 1. Değerlendirme Yaklaşımının İkiye Ayrılması (Test Stratejisi)

Modelin değerlendirilmesi iki farklı aşamada yapılmaktadır (`ml/two_stage_evaluation.py`):

- **Aşama 1 — In-domain Evaluation (Kontrollü Test):**
  Modelin eğitildiği veri setinden %15'lik kısmın ayrılması ile elde edilen (Patient-level split) başarı değerlendirmesidir. Buradaki başarı modelin temel ayrıştırma gücünü gösterir.

- **Aşama 2 — Real-World Style Evaluation:**
  `data/realworld_test/` klasörüne eklenen, gerçek mobil kameralarla çekilmiş veya internetten toplanmış serbest görseller üzerinden yapılan test. Model burada her zaman daha düşük performans gösterecektir; amaç bu farkı ölçmek ve confidence threshold ile yönetmektir.

**Domain Gap ölçümü:** İki aşama arasındaki accuracy farkı raporda otomatik hesaplanır. %15'ten fazla fark ciddi domain shift işaretidir.

## 2. Confidence Threshold (Güven Eşiği) Mekanizması

Backend API'de (`main.py`) ayarlanabilir bir güven eşiği bulunmaktadır:

- Varsayılan değer: **%65 (0.65)** — `CONFIDENCE_THRESHOLD` environment variable ile değiştirilebilir
- Eğer modelin Top-1 tahmini bu eşiğin altındaysa, model zorla tahmin vermez
- Mobil uygulamaya `is_reliable=False` bayrağı gönderilir
- Kullanıcıya "Sonuç güvenilir değil, daha net fotoğraf yükleyin" uyarısı çıkar
- Eşik altındaki tüm görüntüler `data/hard_examples_realworld/` klasörüne otomatik kaydedilir

**Threshold denemeleri:** 0.60 / 0.65 / 0.70 değerleriyle `two_stage_evaluation.py` üzerinden etki analizi yapılabilir.

## 3. Hard Example Mining ve Fine-Tuning

### Toplama Süreci:
1. `error_analysis.py`: Kontrollü test setindeki yanlış/düşük güvenli örnekleri `data/hard_examples_indomain/` klasörüne sınıf alt klasörleriyle toplar
2. `main.py` (backend): Gerçek kullanımda düşük güvenli sonuçları `data/hard_examples_realworld/` klasörüne kaydeder

### Fine-Tuning Süreci (`ml/hard_example_finetune.py`):
- Toplanan hard examples, ana eğitim setine 3x ağırlıkla eklenir (WeightedRandomSampler)
- Model backbone'u kısmen dondurulur (son 2 blok hariç)
- Çok düşük learning rate (0.00005) ile kısa süreli fine-tuning
- Early stopping (patience=3) ile overfit engellenir
- Sonuç `robust_classifier.pth` olarak kaydedilir

## 4. Görüntü Kalite Kontrolü (Quality Gating)

Tahmin yapılmadan önce fotoğraf kalitesi kontrol edilir (`main.py → check_image_quality()`):

| Kontrol | Eşik | Açıklama |
|---------|------|----------|
| Bulanıklık | blur_score < 60 | Kenar varyansı düşükse bulanık |
| Çok karanlık | brightness < 40 | Ortalama piksel değeri düşük |
| Çok parlak | brightness > 230 | Aşırı pozlama |
| Kötü merkezleme | center_var < full_var × 0.4 | Merkezde yeterli detay yok |

Kalitesiz fotoğrafta model tahmin üretmez. Kullanıcıya sorunun ne olduğu (bulanık, karanlık, vb.) açıkça bildirilir.

## 5. Mobil Arayüzde Kullanıcı Yönlendirmesi

- Fotoğraf çekmeden önce net talimatlar (merkeze alma, aydınlatma, bulanıklık)
- Sonuç ekranında her zaman tıbbi uyarı: "Bu sonuç yalnızca ön değerlendirme amaçlıdır. Kesin tanı için dermatoloji uzmanına başvurun."
- Güvenilir olmayan sonuçlarda büyük uyarı ikonu ve "Yeni Fotoğraf Seç" butonu

## 6. Veri Artırma (Augmentation) Stratejisi

Mobil kamera koşullarını taklit etmek amacıyla (`train_finetune.py`):

| Augmentation | Parametre | Amaç |
|-------------|-----------|------|
| RandomResizedCrop | scale=0.7-1.0 | Farklı mesafeler |
| RandomRotation | 20° | Eğik tutma |
| RandomAffine | shear=10, translate=0.1 | Perspektif farkı |
| ColorJitter | brightness=0.3, contrast=0.3 | Farklı ışık |
| GaussianBlur | p=0.3 | Titreme/odak sorunu |

**Yapılmayan:** Aşırı renk değişimi, agresif distorsiyon — tıbbi içerik bozulmamalı.

## 7. Sınıf Yapısı Kararı

Orijinal veri setinde 6 sınıf bulunmaktaydı. Aşağıdaki nedenlerle 4 sınıfa düşürüldü:

| Sınıf | Train | Val | Test | Durum |
|-------|-------|-----|------|-------|
| BCC | 631 | 106 | 108 | ✅ Yeterli |
| ACK | 496 | 117 | 117 | ✅ Yeterli |
| NEV | 158 | 44 | 42 | ⚠️ Az ama kullanılabilir |
| SEK | 156 | 34 | 45 | ⚠️ Az ama kullanılabilir |
| SCC | — | — | — | ❌ Çıkarıldı (192 örnek, karışım yüksek) |
| MEL | — | — | — | ❌ Çıkarıldı (52 örnek, yetersiz) |

Bu karar confusion matrix ve sınıf bazlı F1 skorlarına dayanmaktadır. İlk sürüm için daha güvenilir 4 sınıflı yapı korunmuştur.
