"""
İki Aşamalı Test Yapısı (Two-Stage Evaluation)

Aşama 1: In-Domain Test
  - Kontrollü test setinden (data/test/) metrik hesaplama
  - Bu veri eğitim verisinin dağılımından geliyor

Aşama 2: Real-World Style Evaluation
  - data/hard_examples_realworld/ veya data/realworld_test/ klasöründeki
    gerçek dünya benzeri görüntülerle test
  - Bu serbest, farklı kaynaklardan toplanmış, daha zor görüntülerdir
  - Performans karşılaştırması yapılır
"""
import os
import json
import torch
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import torch.nn as nn
from tqdm import tqdm

DATA_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data"
MODELS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\models"
REPORTS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\reports\outputs"
REALWORLD_DIR = os.path.join(DATA_DIR, "realworld_test")

BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "robust_classifier.pth"
CONFIDENCE_THRESHOLD = 0.65


def evaluate_dataset(model, dataloader, dataset, class_names, stage_name):
    """Tek bir veri seti üzerinde değerlendirme yap"""
    print(f"\n{'=' * 50}")
    print(f"  {stage_name}")
    print(f"{'=' * 50}")
    
    all_preds = []
    all_labels = []
    all_confs = []
    
    model.eval()
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=stage_name):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            max_probs, preds = torch.max(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_confs.extend(max_probs.cpu().numpy().tolist())
    
    # Metrikler
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(len(class_names))), zero_division=0
    )
    
    avg_conf = np.mean(all_confs)
    low_conf_count = sum(1 for c in all_confs if c < CONFIDENCE_THRESHOLD)
    wrong_count = sum(1 for p, l in zip(all_preds, all_labels) if p != l)
    
    # Confidence threshold uygulandığında ne olur?
    filtered_preds = []
    filtered_labels = []
    rejected_count = 0
    for i in range(len(all_preds)):
        if all_confs[i] >= CONFIDENCE_THRESHOLD:
            filtered_preds.append(all_preds[i])
            filtered_labels.append(all_labels[i])
        else:
            rejected_count += 1
    
    filtered_acc = accuracy_score(filtered_labels, filtered_preds) if filtered_preds else 0.0
    
    # Sonuçları yazdır
    print(f"\nToplam örnek: {len(all_labels)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Ortalama Confidence: {avg_conf:.4f}")
    print(f"Yanlış tahmin: {wrong_count}/{len(all_labels)}")
    print(f"Düşük güvenli (< {CONFIDENCE_THRESHOLD}): {low_conf_count}/{len(all_labels)}")
    print(f"\n--- Threshold ({CONFIDENCE_THRESHOLD}) Uygulandıktan Sonra ---")
    print(f"Reddedilen: {rejected_count}/{len(all_labels)}")
    print(f"Kabul edilen doğruluk: {filtered_acc:.4f} ({len(filtered_preds)} örnek üzerinden)")
    
    print(f"\nSınıf bazlı:")
    print(f"{'Sınıf':<10} {'P':>8} {'R':>8} {'F1':>8} {'N':>6}")
    print("-" * 40)
    class_metrics = {}
    for i, cls in enumerate(class_names):
        class_metrics[cls] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i])
        }
        print(f"{cls:<10} {precision[i]:>8.4f} {recall[i]:>8.4f} {f1[i]:>8.4f} {support[i]:>6}")
    
    return {
        "stage": stage_name,
        "total_samples": len(all_labels),
        "accuracy": round(acc, 4),
        "average_confidence": round(avg_conf, 4),
        "wrong_predictions": wrong_count,
        "low_confidence_count": low_conf_count,
        "threshold": CONFIDENCE_THRESHOLD,
        "rejected_by_threshold": rejected_count,
        "accuracy_after_threshold": round(filtered_acc, 4),
        "accepted_samples_after_threshold": len(filtered_preds),
        "class_metrics": class_metrics
    }


def run_two_stage_evaluation():
    print("=" * 60)
    print("İKİ AŞAMALI DEĞERLENDİRME (Two-Stage Evaluation)")
    print(f"Model: {MODEL_NAME}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print("=" * 60)
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Model yükle
    model_path = os.path.join(MODELS_DIR, MODEL_NAME)
    if not os.path.exists(model_path):
        print(f"HATA: {model_path} bulunamadı!")
        return
    
    # In-domain test seti
    test_dir = os.path.join(DATA_DIR, "test")
    if not os.path.exists(test_dir):
        print(f"HATA: {test_dir} bulunamadı!")
        return
    
    indomain_dataset = datasets.ImageFolder(test_dir, eval_transform)
    class_names = indomain_dataset.classes
    num_classes = len(class_names)
    
    model = models.efficientnet_b0(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    results = {}
    
    # ===== AŞAMA 1: In-Domain Test =====
    indomain_loader = DataLoader(indomain_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    results["in_domain"] = evaluate_dataset(
        model, indomain_loader, indomain_dataset, class_names,
        "AŞAMA 1: In-Domain Test (Kontrollü Test Seti)"
    )
    
    # ===== AŞAMA 2: Real-World Style Evaluation =====
    if os.path.exists(REALWORLD_DIR) and any(
        os.path.isdir(os.path.join(REALWORLD_DIR, d)) for d in os.listdir(REALWORLD_DIR)
    ):
        try:
            realworld_dataset = datasets.ImageFolder(REALWORLD_DIR, eval_transform)
            if len(realworld_dataset) > 0:
                realworld_loader = DataLoader(realworld_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
                results["real_world"] = evaluate_dataset(
                    model, realworld_loader, realworld_dataset, class_names,
                    "AŞAMA 2: Real-World Style Test (Serbest Görseller)"
                )
            else:
                print(f"\n⚠️  {REALWORLD_DIR} boş. Aşama 2 atlanıyor.")
                results["real_world"] = {"stage": "AŞAMA 2", "status": "VERİ YOK"}
        except Exception as e:
            print(f"\n⚠️  Real-world verisi yüklenemedi: {e}")
            results["real_world"] = {"stage": "AŞAMA 2", "status": f"HATA: {str(e)}"}
    else:
        print(f"\n⚠️  Real-world test klasörü ({REALWORLD_DIR}) bulunamadı veya boş.")
        print(f"   Bu klasörü oluşturup içine sınıf alt klasörleriyle gerçek dünya görselleri ekleyin:")
        print(f"   {REALWORLD_DIR}/ACK/")
        print(f"   {REALWORLD_DIR}/BCC/")
        print(f"   {REALWORLD_DIR}/NEV/")
        print(f"   {REALWORLD_DIR}/SEK/")
        results["real_world"] = {"stage": "AŞAMA 2", "status": "KLASÖR BULUNAMADI"}
    
    # ===== KARŞILAŞTIRMA =====
    print(f"\n{'=' * 60}")
    print("KARŞILAŞTIRMA ÖZETİ")
    print(f"{'=' * 60}")
    
    if "accuracy" in results.get("in_domain", {}):
        r1 = results["in_domain"]
        print(f"\n📊 In-Domain:")
        print(f"   Accuracy: {r1['accuracy']:.4f}")
        print(f"   Threshold sonrası accuracy: {r1['accuracy_after_threshold']:.4f} ({r1['accepted_samples_after_threshold']}/{r1['total_samples']} kabul)")
    
    if "accuracy" in results.get("real_world", {}):
        r2 = results["real_world"]
        print(f"\n📊 Real-World:")
        print(f"   Accuracy: {r2['accuracy']:.4f}")
        print(f"   Threshold sonrası accuracy: {r2['accuracy_after_threshold']:.4f} ({r2['accepted_samples_after_threshold']}/{r2['total_samples']} kabul)")
        
        gap = r1["accuracy"] - r2["accuracy"]
        print(f"\n🔍 Domain gap: {gap:.4f} ({gap*100:.1f}% performans farkı)")
        if gap > 0.15:
            print("   ⚠️  Ciddi domain shift tespit edildi. Augmentation ve kalite kontrolü kritik.")
        elif gap > 0.05:
            print("   ℹ️  Beklenen seviyede domain gap. Threshold mekanizması yardımcı olacaktır.")
        else:
            print("   ✅ Düşük domain gap. Model gerçek dünyaya iyi genelleme yapıyor.")
    
    # Rapor kaydet
    report_path = os.path.join(REPORTS_DIR, "two_stage_evaluation.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"\nRapor kaydedildi: {report_path}")


if __name__ == "__main__":
    run_two_stage_evaluation()
