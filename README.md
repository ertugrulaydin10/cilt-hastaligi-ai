# Yapay Zekâ Destekli Mobil Cilt Hastalığı Ön Değerlendirme Sistemi

Bu proje, TÜBİTAK 2242 Üniversite Öğrencileri Araştırma Projeleri Yarışması konseptine uygun olarak hazırlanmış, uçtan uca çalışan bir prototiptir. Sistem; React Native (Expo) mobil uygulaması, FastAPI destekli bir çıkarım (inference) sunucusu ve PyTorch tabanlı derin öğrenme (EfficientNet-B0) modelinden oluşmaktadır.

> ⚠️ **Önemli:** Bu sistem kesin tanı koymaz, yalnızca ön değerlendirme sunar. Kontrollü test setinde umut verici sonuçlar elde edilmesine rağmen, gerçek mobil kullanımda domain shift etkisi nedeniyle performans düşüşü gözlemlenmiştir. Kalite kontrolü ve güven eşiği mekanizmalarıyla bu sorun hafifletilmiştir.

## Proje Bileşenleri

| Dizin | Açıklama |
|-------|----------|
| `mobile/` | React Native (Expo) mobil uygulama |
| `backend/` | FastAPI Python sunucusu (inference + kalite kontrol) |
| `ml/` | Model eğitimi, hata analizi, hard example fine-tuning |
| `data/` | Train/Val/Test verileri, hard examples, realworld test seti |
| `reports/` | Otomatik rapor üretimi ve metrik çıktıları |
| `docs/` | Strateji belgeleri ve analiz raporları |

## ML Pipeline Scriptleri

| Script | İşlev |
|--------|-------|
| `ml/data_prep.py` | Ham veri setini train/val/test olarak böler (patient-level split) |
| `ml/train_finetune.py` | Robust fine-tuning (augmentation, class weights, early stopping, test metrik) |
| `ml/error_analysis.py` | Hata analizi, confusion matrix, class-wise metrikler, hard example toplama |
| `ml/hard_example_finetune.py` | Toplanan zor örneklerle ek fine-tuning |
| `ml/two_stage_evaluation.py` | İki aşamalı test: In-domain vs Real-world karşılaştırma |

## Kurulum ve Çalıştırma

### 1. Python Gereksinimleri
```bash
pip install -r requirements.txt
```

### 2. Veri Hazırlama
```bash
cd ml
python data_prep.py
```

### 3. Model Eğitimi (Robust Fine-Tuning)
```bash
cd ml
python train_finetune.py
```
Eğitim sonunda otomatik olarak test seti metrikleri ve confusion matrix üretilir.

### 4. Hata Analizi
```bash
cd ml
python error_analysis.py
```
Yanlış tahminler ve düşük güvenli örnekler `data/hard_examples_indomain/` klasörüne toplanır.

### 5. Hard Example Fine-Tuning (Opsiyonel)
```bash
cd ml
python hard_example_finetune.py
```

### 6. İki Aşamalı Değerlendirme
```bash
cd ml
python two_stage_evaluation.py
```
> Not: Real-world testi için `data/realworld_test/` klasörüne sınıf alt klasörleriyle gerçek dünya görselleri eklemeniz gerekir.

### 7. Backend (API) Sunucusu
```bash
cd backend
python main.py
```
Sunucu `http://0.0.0.0:8000` adresinde dinler. Confidence threshold `CONFIDENCE_THRESHOLD` environment variable ile ayarlanabilir (varsayılan: 0.65).

### 8. Rapor Üretimi
```bash
cd reports
python generate_report.py
```

### 9. Mobil Uygulama
```bash
cd mobile
npm install
npx expo start
```
Telefonunuza "Expo Go" uygulamasını indirin ve QR kodu okutun. Uygulamada sunucu IP adresini girin.

## Güvenilirlik Mekanizmaları

- **Confidence Threshold:** Düşük güvenli tahminler kullanıcıya gösterilmez
- **Fotoğraf Kalite Kontrolü:** Bulanık, karanlık, aşırı parlak veya kötü merkezlenmiş fotoğraflar reddedilir
- **Hard Example Mining:** Zor örnekler otomatik toplanır ve fine-tuning'e dahil edilir
- **İki Aşamalı Test:** In-domain ve real-world performans ayrı ayrı ölçülür
- **Kullanıcı Yönlendirmesi:** Net çekim talimatları ve kalıcı tıbbi uyarılar

## Etik ve Tıbbi Uyarı

Bu uygulama **kesinlikle bir tıbbi tanı koymaz**. Sadece yapay zekâ tabanlı bir ön değerlendirme sunar. Sistem, kontrollü testlerde umut verici sonuçlar elde etmesine rağmen, mobil cihazlarla çekilen serbest görsellerde performans düşüşü (domain shift) yaşayabilmektedir. Bu nedenle güven eşiği (confidence threshold) ve fotoğraf kalite kontrolleri ile desteklenmiştir. Her zaman kesin tanı için bir dermatoloğa başvurulması gerektiği vurgulanmıştır.
