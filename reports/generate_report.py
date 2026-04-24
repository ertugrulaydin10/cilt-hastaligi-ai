"""
TÜBİTAK 2242 Proje Raporu Üretici - Final Versiyon
Gerçek eğitim metriklerini ve proje detaylarını kullanarak profesyonel rapor üretir.
"""
import os
import json
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT

REPORTS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\reports\outputs"
METRICS_FILE = os.path.join(REPORTS_DIR, "metrics.json")
CM_FILE = os.path.join(REPORTS_DIR, "confusion_matrix.png")
TRAIN_CURVE_FILE = os.path.join(REPORTS_DIR, "training_curves.png")
TRAIN_CURVE_ALT = os.path.join(REPORTS_DIR, "training_curve.png")
CONF_DIST_FILE = os.path.join(REPORTS_DIR, "confidence_distribution.png")
ERROR_FILE = os.path.join(REPORTS_DIR, "error_analysis_report.json")
OUTPUT_DOC = os.path.join(r"C:\tübitak_proje\cilt_hastaligi_projesi\reports", "TUBITAK_2242_Proje_Raporu.docx")


def add_styled_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    return h


def add_table_row(table, cells_data, bold=False):
    row = table.add_row()
    for i, text in enumerate(cells_data):
        cell = row.cells[i]
        cell.text = str(text)
        if bold:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.bold = True


def create_report():
    # Metrikler yükle
    if not os.path.exists(METRICS_FILE):
        print(f"HATA: {METRICS_FILE} bulunamadı!")
        print("Lütfen önce 'python ml/train_finetune.py' ile eğitimi çalıştırın.")
        return

    with open(METRICS_FILE, 'r', encoding='utf-8') as f:
        metrics = json.load(f)

    # Hata analizi varsa yükle
    error_data = None
    if os.path.exists(ERROR_FILE):
        with open(ERROR_FILE, 'r', encoding='utf-8') as f:
            error_data = json.load(f)

    doc = Document()

    # Sayfa marjlarını ayarla
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # ======================== KAPAK ========================
    doc.add_paragraph()
    doc.add_paragraph()
    
    title = doc.add_heading('', level=0)
    run = title.add_run('YAPAY ZEKÂ DESTEKLİ MOBİL CİLT HASTALIĞI ÖN DEĞERLENDİRME SİSTEMİ')
    run.font.size = Pt(20)
    title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    run = subtitle.add_run('TÜBİTAK 2242 Üniversite Öğrencileri Araştırma Proje Yarışmaları\n2026/1 Dönemi')
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x34, 0x49, 0x5E)

    doc.add_paragraph()
    
    info = doc.add_paragraph()
    info.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    run = info.add_run('Proje Alanı: Bilgisayar Bilimleri / Yapay Zekâ\nNisan 2026')
    run.font.size = Pt(12)

    doc.add_page_break()

    # ======================== 1. ÖZET ========================
    add_styled_heading(doc, '1. Proje Özeti', level=1)
    doc.add_paragraph(
        "Bu proje, mobil cihazlar aracılığıyla çekilen cilt lezyonu görüntülerini derin öğrenme ile analiz ederek "
        "kullanıcılara ön değerlendirme sunan uçtan uca çalışan bir prototip sistem geliştirmektedir. "
        "Sistem; React Native (Expo) tabanlı mobil uygulama, FastAPI destekli Python backend sunucusu ve "
        "PyTorch tabanlı EfficientNet-B0 sınıflandırma modelinden oluşmaktadır. "
        "Proje, kesin tıbbi tanı koymayı değil, kullanıcıyı dermatoloji uzmanına yönlendiren bir "
        "ön değerlendirme (triage) aracı olarak tasarlanmıştır."
    )

    # ======================== 2. GİRİŞ / PROBLEM ========================
    add_styled_heading(doc, '2. Giriş ve Problem Tanımı', level=1)
    doc.add_paragraph(
        "Cilt kanseri dünya genelinde en yaygın kanser türlerinden biridir. Erken teşhis, tedavi başarısını "
        "önemli ölçüde artırmaktadır. Ancak birçok kişi, cilt lezyonlarını ihmal etmekte veya dermatoloji "
        "uzmanına erişim konusunda güçlük çekmektedir. Mobil cihazların yaygınlaşmasıyla birlikte, "
        "yapay zekâ destekli ön değerlendirme sistemleri bu boşluğu doldurmak için umut verici bir "
        "çözüm sunmaktadır."
    )
    doc.add_paragraph(
        "Bu projenin amacı, kullanıcının telefonuyla çektiği cilt lezyonu fotoğrafını analiz ederek "
        "olası hastalık sınıflarını ve güven skorlarını sunmak, düşük güvenli sonuçlarda uyarı vererek "
        "gereksiz panikten kaçınmak ve kullanıcıyı uzman hekime yönlendirmektir."
    )

    # ======================== 3. MATERYAL VE YÖNTEM ========================
    add_styled_heading(doc, '3. Materyal ve Yöntem', level=1)

    # 3.1 Veri Seti
    add_styled_heading(doc, '3.1. Veri Seti', level=2)
    doc.add_paragraph(
        "Projede, dermatolojik görüntülerden oluşan açık kaynaklı bir veri seti kullanılmıştır. "
        "Orijinal veri setinde 6 farklı sınıf (BCC, ACK, NEV, SEK, SCC, MEL) ve toplam 2298 görüntü "
        "bulunmaktadır. Ancak SCC sınıfının yalnızca 192 ve MEL sınıfının yalnızca 52 örneğe sahip olması, "
        "bu sınıflarda güvenilir sınıflandırma yapılmasını zorlaştırmıştır. Bu nedenle yeterli "
        "örnek sayısına sahip ve klinik açıdan anlamlı 4 sınıf seçilmiştir:"
    )

    # Sınıf tablosu
    table = doc.add_table(rows=1, cols=4)
    table.style = 'Light Shading Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Sınıf Kodu'
    hdr_cells[1].text = 'Hastalık Adı'
    hdr_cells[2].text = 'Toplam Örnek'
    hdr_cells[3].text = 'Tip'

    class_info = [
        ('ACK', 'Aktinik Keratoz', '730', 'Öncül Lezyon'),
        ('BCC', 'Bazal Hücreli Karsinom', '845', 'Malign'),
        ('NEV', 'Nevüs (Normal Ben)', '244', 'Benign'),
        ('SEK', 'Seboreik Keratoz', '235', 'Benign'),
    ]
    for row_data in class_info:
        add_table_row(table, row_data)

    doc.add_paragraph()
    doc.add_paragraph(
        "Toplam 2054 görüntü, Patient-Level Split yöntemiyle ayrıştırılmıştır. "
        "Bu yöntem, aynı hastaya ait farklı açılardan çekilmiş görüntülerin hem eğitim hem test setine "
        "düşmesini (data leakage) engellemektedir."
    )

    # Veri bölme tablosu
    table2 = doc.add_table(rows=1, cols=5)
    table2.style = 'Light Shading Accent 1'
    table2.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table2.rows[0].cells
    hdr[0].text = 'Set'
    hdr[1].text = 'ACK'
    hdr[2].text = 'BCC'
    hdr[3].text = 'NEV'
    hdr[4].text = 'SEK'

    add_table_row(table2, ['Eğitim (Train) %70', '496', '631', '158', '156'])
    add_table_row(table2, ['Doğrulama (Val) %15', '117', '106', '44', '34'])
    add_table_row(table2, ['Test %15', '117', '108', '42', '45'])
    add_table_row(table2, ['TOPLAM', '730', '845', '244', '235'], bold=True)

    # 3.2 Model Mimarisi
    add_styled_heading(doc, '3.2. Model Mimarisi', level=2)
    doc.add_paragraph(
        "Transfer öğrenme yöntemiyle EfficientNet-B0 mimarisi kullanılmıştır. ImageNet üzerinde "
        "önceden eğitilmiş ağırlıklar temel alınarak, sınıflandırıcı katmanı 4 sınıfa uyarlanmıştır. "
        "EfficientNet-B0, düşük parametre sayısı (~5.3M) ile yüksek doğruluk dengesi sunması "
        "nedeniyle mobil uyumlu bir mimari olarak tercih edilmiştir."
    )

    # 3.3 Eğitim Stratejisi
    add_styled_heading(doc, '3.3. Eğitim Stratejisi', level=2)

    epochs = metrics.get('epochs_trained', metrics.get('epochs', 10))
    
    doc.add_paragraph("Eğitim sürecinde aşağıdaki teknikler uygulanmıştır:")
    doc.add_paragraph(f"• Epoch sayısı: {epochs} (Early Stopping ile overfitting önlendi)", style='List Bullet')
    doc.add_paragraph("• Optimizer: AdamW (weight decay=1e-4)", style='List Bullet')
    doc.add_paragraph("• Learning Rate: 0.0001", style='List Bullet')
    doc.add_paragraph("• Batch Size: 16", style='List Bullet')
    doc.add_paragraph("• Kayıp Fonksiyonu: CrossEntropyLoss (sınıf ağırlıklı / class-weighted)", style='List Bullet')

    doc.add_paragraph(
        "\nSınıf dengesizliğini gidermek için sklearn.compute_class_weight ile hesaplanan "
        "balanced class weights, kayıp fonksiyonuna uygulanmıştır."
    )

    # 3.4 Veri Artırma
    add_styled_heading(doc, '3.4. Veri Artırma (Data Augmentation)', level=2)
    doc.add_paragraph(
        "Mobil kamera koşullarını simüle etmek amacıyla eğitim setine aşağıdaki dönüşümler uygulanmıştır:"
    )
    doc.add_paragraph("• RandomResizedCrop (scale=0.7–1.0): Farklı çekim mesafeleri", style='List Bullet')
    doc.add_paragraph("• RandomRotation (±20°): Eğik tutma senaryoları", style='List Bullet')
    doc.add_paragraph("• RandomAffine (shear=10°, translate=0.1): Perspektif farkları", style='List Bullet')
    doc.add_paragraph("• ColorJitter (brightness=0.3, contrast=0.3): Farklı ışık koşulları", style='List Bullet')
    doc.add_paragraph("• GaussianBlur (p=0.3): Hafif odak/titreme sorunları", style='List Bullet')
    doc.add_paragraph(
        "\nTıbbi lezyonun yapısal bütünlüğünü bozmamak adına agresif renk bozma veya "
        "aşırı geometrik distorsiyon kullanılmamıştır."
    )

    # ======================== 4. BULGULAR ========================
    add_styled_heading(doc, '4. Bulgular ve Sonuçlar', level=1)

    acc = metrics['accuracy'] * 100
    f1 = metrics['f1_score'] * 100
    prec = metrics['precision'] * 100
    rec = metrics['recall'] * 100

    doc.add_paragraph(
        f"Model, {epochs} epoch boyunca eğitildikten sonra tamamen görülmemiş test seti "
        f"(312 görüntü) üzerinde değerlendirilmiştir."
    )

    # Metrik tablosu
    table3 = doc.add_table(rows=1, cols=2)
    table3.style = 'Light Shading Accent 1'
    table3.alignment = WD_TABLE_ALIGNMENT.CENTER
    table3.rows[0].cells[0].text = 'Metrik'
    table3.rows[0].cells[1].text = 'Değer'

    add_table_row(table3, ['Doğruluk (Accuracy)', f'%{acc:.2f}'])
    add_table_row(table3, ['F1-Skoru (Weighted)', f'%{f1:.2f}'])
    add_table_row(table3, ['Kesinlik (Precision)', f'%{prec:.2f}'])
    add_table_row(table3, ['Duyarlılık (Recall)', f'%{rec:.2f}'])

    doc.add_paragraph()

    # Hata analizi bulguları
    if error_data:
        doc.add_paragraph(
            f"Hata analizinde, test setindeki 312 görüntüden {error_data.get('total_wrong_predictions', '?')} "
            f"tanesinin yanlış sınıflandırıldığı, {error_data.get('total_low_confidence_correct', '?')} "
            f"tanesinin ise doğru ancak düşük güvenle tahmin edildiği tespit edilmiştir."
        )

        confused = error_data.get('most_confused_pairs', {})
        if confused:
            doc.add_paragraph("En çok karışan sınıf çiftleri:")
            for pair, count in list(confused.items())[:5]:
                doc.add_paragraph(f"{pair}: {count} kez", style='List Bullet')
            doc.add_paragraph(
                "\nACK (Aktinik Keratoz) ve BCC (Bazal Hücreli Karsinom) sınıflarının birbirine en çok "
                "karıştığı görülmüştür. Bu, bu iki lezyonun dermoskopik görünümlerinin benzer olmasından "
                "kaynaklanmaktadır ve literatürde de bilinen bir zorluktur."
            )

    # Grafikler
    add_styled_heading(doc, '4.1. Eğitim Eğrileri', level=2)
    curve = TRAIN_CURVE_FILE if os.path.exists(TRAIN_CURVE_FILE) else TRAIN_CURVE_ALT
    if os.path.exists(curve):
        doc.add_picture(curve, width=Inches(5.5))
        last = doc.paragraphs[-1]
        last.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    else:
        doc.add_paragraph("[Eğitim eğrisi grafiği henüz üretilmedi]")

    add_styled_heading(doc, '4.2. Hata Matrisi (Confusion Matrix)', level=2)
    if os.path.exists(CM_FILE):
        doc.add_picture(CM_FILE, width=Inches(4.5))
        last = doc.paragraphs[-1]
        last.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
    else:
        doc.add_paragraph("[Confusion matrix henüz üretilmedi]")

    if os.path.exists(CONF_DIST_FILE):
        add_styled_heading(doc, '4.3. Güven Skoru Dağılımı', level=2)
        doc.add_paragraph(
            "Aşağıdaki grafik, doğru ve yanlış tahminlerdeki model güven skorlarının dağılımını göstermektedir. "
            "Güven eşiği (0.65) çizgisi ile bu eşiğin altında kalan tahminlerin filtreleneceği görülmektedir."
        )
        doc.add_picture(CONF_DIST_FILE, width=Inches(5.0))
        last = doc.paragraphs[-1]
        last.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

    # ======================== 5. SİSTEM MİMARİSİ ========================
    add_styled_heading(doc, '5. Sistem Mimarisi', level=1)
    doc.add_paragraph(
        "Sistem üç ana bileşenden oluşmaktadır:"
    )
    doc.add_paragraph("1. Mobil Uygulama (React Native / Expo): Kullanıcıdan fotoğraf alır, backend API'ye gönderir, "
                      "sonuçları görselleştirir ve tıbbi uyarıları gösterir.", style='List Number')
    doc.add_paragraph("2. Backend Sunucu (Python / FastAPI): Görüntü kalite kontrolü yapar, model inference çalıştırır, "
                      "güven eşiği uygular ve JSON yanıt döndürür.", style='List Number')
    doc.add_paragraph("3. ML Pipeline (PyTorch): Veri hazırlama, model eğitimi, hata analizi ve "
                      "hard example fine-tuning süreçlerini yönetir.", style='List Number')

    # ======================== 6. GÜVENİLİRLİK MEKANİZMALARI ========================
    add_styled_heading(doc, '6. Gerçek Dünya Güvenilirliği', level=1)
    doc.add_paragraph(
        "Kontrollü test setinde elde edilen sonuçlar umut verici olsa da, gerçek mobil kullanımda "
        "farklı kamera sensörleri, ışık koşulları ve çekim açıları nedeniyle performans düşüşü (domain shift) "
        "beklenmektedir. Bu sorunu yönetmek için aşağıdaki mekanizmalar geliştirilmiştir:"
    )

    add_styled_heading(doc, '6.1. Güven Eşiği (Confidence Threshold)', level=2)
    doc.add_paragraph(
        "Model tahmininin güven skoru %65'in altında kaldığında, sonuç kullanıcıya gösterilmemektedir. "
        "Bunun yerine 'Sonuç güvenilir değil, daha net fotoğraf yükleyin' uyarısı verilmektedir. "
        "Bu eşik, environment variable ile ayarlanabilir olup, 0.60–0.70 aralığında test edilmiştir."
    )

    add_styled_heading(doc, '6.2. Fotoğraf Kalite Kontrolü', level=2)
    doc.add_paragraph("Tahmin yapılmadan önce fotoğraf şu kriterlere göre kontrol edilmektedir:")
    doc.add_paragraph("• Bulanıklık tespiti (kenar varyans analizi)", style='List Bullet')
    doc.add_paragraph("• Aşırı karanlık veya parlak görüntü kontrolü", style='List Bullet')
    doc.add_paragraph("• Lezyonun merkezde olup olmadığının kontrolü (merkez-kenar varyans karşılaştırması)", style='List Bullet')
    doc.add_paragraph(
        "Kalitesiz fotoğraflarda model tahmin üretmez, kullanıcıya sorunun ne olduğu açıkça bildirilir."
    )

    add_styled_heading(doc, '6.3. Hard Example Fine-Tuning', level=2)
    doc.add_paragraph(
        "Hata analizinde tespit edilen yanlış tahmin edilen ve düşük güvenli örnekler otomatik olarak "
        "toplanmakta ve bu 'zor örnekler' ile modele ek fine-tuning uygulanmaktadır. "
        "Zor örnekler, normal örneklere göre 3 kat daha fazla ağırlıkla örneklenmektedir."
    )

    # ======================== 7. ETİK VE KISITLAR ========================
    add_styled_heading(doc, '7. Etik Değerlendirme ve Kısıtlar', level=1)
    doc.add_paragraph(
        "Bu sistem kesinlikle tıbbi tanı koymamaktadır. Yalnızca ön değerlendirme amaçlı bir "
        "karar destek aracıdır. Uygulama arayüzünde ve API yanıtlarında bu durum açıkça belirtilmekte, "
        "her sonuçta kullanıcıya dermatoloji uzmanına başvurması tavsiye edilmektedir."
    )
    doc.add_paragraph("Sistemin bilinen kısıtları:")
    doc.add_paragraph("• Kontrollü test setinde %77 doğruluk, gerçek mobil kullanımda daha düşük olabilir", style='List Bullet')
    doc.add_paragraph("• ACK ve BCC sınıfları arasında yüksek karışma oranı bulunmaktadır", style='List Bullet')
    doc.add_paragraph("• NEV ve SEK sınıflarında sınırlı eğitim verisi mevcuttur", style='List Bullet')
    doc.add_paragraph("• Veri setinde bulunmayan hastalık türlerini tanıyamamaktadır", style='List Bullet')

    # ======================== 8. SONUÇ VE İLERİ ÇALIŞMALAR ========================
    add_styled_heading(doc, '8. Sonuç ve İleri Çalışmalar', level=1)
    doc.add_paragraph(
        f"Bu projede, EfficientNet-B0 tabanlı transfer öğrenme ile 4 sınıflı cilt lezyonu sınıflandırma "
        f"modeli geliştirilmiş ve %{acc:.1f} doğruluk, %{f1:.1f} F1-skoru elde edilmiştir. "
        f"Model, FastAPI backend ve React Native mobil uygulama ile entegre edilerek uçtan uca "
        f"çalışan bir prototip haline getirilmiştir."
    )
    doc.add_paragraph(
        "Sistemin gerçek dünya güvenilirliğini artırmak için güven eşiği, fotoğraf kalite kontrolü, "
        "hard example mining ve iki aşamalı test yapısı gibi mekanizmalar eklenmiştir. "
        "İlerleyen çalışmalarda sınıf sayısının artırılması, daha büyük veri setleri ile eğitim ve "
        "federated learning gibi gizlilik korumalı yaklaşımların denenmesi planlanmaktadır."
    )

    # ======================== 9. KAYNAKLAR ========================
    add_styled_heading(doc, '9. Kaynaklar', level=1)
    doc.add_paragraph("[1] Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for CNNs. ICML.")
    doc.add_paragraph("[2] Esteva, A., et al. (2017). Dermatologist-level classification of skin cancer with deep neural networks. Nature, 542(7639).")
    doc.add_paragraph("[3] Tschandl, P., et al. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5.")
    doc.add_paragraph("[4] He, K., et al. (2016). Deep Residual Learning for Image Recognition. CVPR.")

    # Kaydet
    os.makedirs(os.path.dirname(OUTPUT_DOC), exist_ok=True)
    doc.save(OUTPUT_DOC)
    print(f"\n{'='*60}")
    print(f"RAPOR BASARIYLA OLUSTURULDU!")
    print(f"Dosya: {OUTPUT_DOC}")
    print(f"{'='*60}")


if __name__ == "__main__":
    create_report()
