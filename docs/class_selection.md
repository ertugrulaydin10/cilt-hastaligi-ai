# Veri Seti Analizi ve Sınıf Seçimi Gerekçesi

## 1. Veri Seti Yapısı ve Analizi
Projeye sağlanan yeni veri seti (PAD-UFES-20 formatına benzer), toplam 2298 adet cilt lezyonu görüntüsü ve `metadata.csv` etiket dosyasından oluşmaktadır. Görüntüler `imgs_part_1`, `imgs_part_2` ve `imgs_part_3` olmak üzere 3 alt klasöre bölünmüştür.

Problem, proje talimatına uygun olarak **Image Classification (Görüntü Sınıflandırma)** olarak ele alınacaktır.

## 2. Kullanılabilir Sınıflar ve Örnek Sayıları
Veri setinde yer alan toplam 6 farklı sınıfın dağılımı şu şekildedir:
- **BCC (Basal Cell Carcinoma):** 845 örnek (%36.8)
- **ACK (Actinic Keratosis):** 730 örnek (%31.8)
- **NEV (Nevus - Ben):** 244 örnek (%10.6)
- **SEK (Seborrheic Keratosis):** 235 örnek (%10.2)
- **SCC (Squamous Cell Carcinoma):** 192 örnek (%8.4)
- **MEL (Melanoma):** 52 örnek (%2.3)

## 3. Seçilen Sınıf Seti ve Seçim Gerekçesi
Modelin kararlı bir şekilde eğitilebilmesi, aşırı öğrenmenin (overfitting) önüne geçilmesi ve mobil cihazdan alınacak "Ön Değerlendirme" senaryosunda yüksek başarım elde edilmesi için en mantıklı olan **ilk 4 sınıfın (BCC, ACK, NEV, SEK)** seçilmesine karar verilmiştir.

**Gerekçeler:**
1. **Veri Dengesizliği (Class Imbalance):** MEL (Melanoma) sınıfı yalnızca 52 örneğe sahiptir. Derin öğrenme algoritmalarının sadece 52 örnekle bu kadar ölümcül bir hastalığı genelleştirmesi zordur ve yüksek oranda yanlış negatif (False Negative) üretebilir. Bu da mobil sağlık uygulamalarında etik ve güvenlik riskleri barındırır.
2. **Klinik Önem ve Uygulanabilirlik:** BCC ve ACK (toplam ~1500 örnek) veri setinin %68'ini oluşturmaktadır. Bu sınıflar güneş kaynaklı hasarlarda en sık karşılaşılan öncül ve temel kanser türleridir. 
3. **Ayrışabilirlik:** NEV (normal ben) ve SEK (iyi huylu lezyon) sınıfları, BCC ve ACK ile kıyaslanabilmesi açısından modelin "kötü huylu" ve "iyi huylu" ayrımını (ayırt edici özelliklerini) öğrenmesi için mükemmel bir zıt kutup (baseline) sağlar.

İlk versiyonda model, bu 4 sınıfa (BCC, ACK, NEV, SEK) odaklanacak şekilde eğitilecektir. SCC ve MEL örnekleri eğitim pipeline'ından hariç tutularak sınıf dengesi korunacaktır.
