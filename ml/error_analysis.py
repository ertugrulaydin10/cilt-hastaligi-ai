import os
import json
import torch
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import shutil
import torch.nn as nn
from tqdm import tqdm

DATA_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data\test"
MODELS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\models"
HARD_EXAMPLES_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data\hard_examples_indomain"
REPORTS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\reports\outputs"

BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIDENCE_THRESHOLD = 0.60

# Hangi modeli analiz edeceğimizi seç
MODEL_NAME = "robust_classifier.pth"  # veya "best_classifier.pth"


def analyze_errors():
    """
    Hata analizi: 
    - Yanlış tahmin edilen örnekleri toplar
    - Her yanlış örnek için dosya adı, gerçek etiket, tahmin, confidence, top-N kaydeder
    - En çok karışan sınıf çiftlerini çıkarır
    - Confusion matrix görselleştirir
    - Class-wise precision, recall, F1 üretir
    """
    print("=" * 60)
    print("HATA ANALİZ MODÜLÜ")
    print(f"Model: {MODEL_NAME}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print("=" * 60)
    
    os.makedirs(HARD_EXAMPLES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = datasets.ImageFolder(DATA_DIR, data_transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    class_names = dataset.classes
    
    print(f"\nSınıflar: {class_names}")
    print(f"Test seti toplam görüntü: {len(dataset)}")
    
    # Sınıf dağılımı
    class_counts = {}
    for _, label in dataset.samples:
        name = class_names[label]
        class_counts[name] = class_counts.get(name, 0) + 1
    print(f"Test sınıf dağılımı: {class_counts}")
    
    # Model yükle
    model_path = os.path.join(MODELS_DIR, MODEL_NAME)
    if not os.path.exists(model_path):
        print(f"HATA: {model_path} bulunamadı!")
        return
        
    model = models.efficientnet_b0(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()

    error_log = []
    confusion_pairs = {}
    
    all_preds = []
    all_labels = []
    all_confidences = []

    print("\nTest seti üzerinden tahminler alınıyor...")
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(tqdm(dataloader)):
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(inputs)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            for j in range(inputs.size(0)):
                idx = i * BATCH_SIZE + j
                img_path, true_label_idx = dataset.samples[idx]
                
                probs = probabilities[j].cpu().numpy()
                true_label = class_names[true_label_idx]
                
                pred_label_idx = int(probs.argmax())
                pred_label = class_names[pred_label_idx]
                confidence = float(probs[pred_label_idx])
                
                all_preds.append(pred_label_idx)
                all_labels.append(true_label_idx)
                all_confidences.append(confidence)
                
                # Hata durumu: Yanlış tahmin VEYA düşük confidence
                if pred_label != true_label or confidence < CONFIDENCE_THRESHOLD:
                    filename = os.path.basename(img_path)
                    
                    # Hard example klasörüne kopyala (sınıf alt klasörüyle)
                    hard_cls_dir = os.path.join(HARD_EXAMPLES_DIR, true_label)
                    os.makedirs(hard_cls_dir, exist_ok=True)
                    dest_path = os.path.join(hard_cls_dir, f"{pred_label}_{confidence:.2f}_{filename}")
                    try:
                        shutil.copy(img_path, dest_path)
                    except Exception:
                        pass
                    
                    # Top-N hesapla
                    top_n = [{"class": class_names[k], "score": round(float(probs[k]), 4)} for k in range(len(class_names))]
                    top_n.sort(key=lambda x: x["score"], reverse=True)
                    
                    error_log.append({
                        "filename": filename,
                        "true_class": true_label,
                        "predicted_class": pred_label,
                        "confidence": round(confidence, 4),
                        "is_wrong_prediction": pred_label != true_label,
                        "is_low_confidence": confidence < CONFIDENCE_THRESHOLD,
                        "top_predictions": top_n
                    })
                    
                    if pred_label != true_label:
                        pair_name = f"{true_label} -> {pred_label}"
                        confusion_pairs[pair_name] = confusion_pairs.get(pair_name, 0) + 1

    # ===== CLASS-WISE METRİKLER =====
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=list(range(len(class_names))), zero_division=0
    )
    
    class_metrics = {}
    print("\n" + "=" * 60)
    print("SINIF BAZLI METRİKLER")
    print("=" * 60)
    print(f"{'Sınıf':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Destek':>10}")
    print("-" * 50)
    for i, cls in enumerate(class_names):
        class_metrics[cls] = {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i])
        }
        print(f"{cls:<10} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f} {support[i]:>10}")
    
    # Genel metrikler
    from sklearn.metrics import accuracy_score
    overall_acc = accuracy_score(all_labels, all_preds)
    print(f"\nGenel Accuracy: {overall_acc:.4f}")
    
    # Ortalama confidence
    avg_conf = np.mean(all_confidences)
    low_conf_count = sum(1 for c in all_confidences if c < CONFIDENCE_THRESHOLD)
    print(f"Ortalama Confidence: {avg_conf:.4f}")
    print(f"Düşük Confidence (< {CONFIDENCE_THRESHOLD}) örnek sayısı: {low_conf_count}/{len(all_confidences)}")

    # ===== CONFUSION MATRIX =====
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix (Hata Matrisi)')
    plt.ylabel('Gerçek Sınıf')
    plt.xlabel('Tahmin Edilen Sınıf')
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix_analysis.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\nConfusion Matrix kaydedildi: {cm_path}")

    # ===== CONFIDENCE DAĞILIMI =====
    plt.figure(figsize=(10, 5))
    correct_confs = [all_confidences[i] for i in range(len(all_confidences)) if all_preds[i] == all_labels[i]]
    wrong_confs = [all_confidences[i] for i in range(len(all_confidences)) if all_preds[i] != all_labels[i]]
    
    plt.hist(correct_confs, bins=20, alpha=0.7, label=f'Doğru Tahminler (n={len(correct_confs)})', color='#27AE60')
    plt.hist(wrong_confs, bins=20, alpha=0.7, label=f'Yanlış Tahminler (n={len(wrong_confs)})', color='#E74C3C')
    plt.axvline(x=CONFIDENCE_THRESHOLD, color='orange', linestyle='--', label=f'Eşik = {CONFIDENCE_THRESHOLD}')
    plt.xlabel('Confidence')
    plt.ylabel('Örnek Sayısı')
    plt.title('Doğru vs Yanlış Tahminlerde Confidence Dağılımı')
    plt.legend()
    plt.tight_layout()
    conf_dist_path = os.path.join(REPORTS_DIR, "confidence_distribution.png")
    plt.savefig(conf_dist_path, dpi=150)
    plt.close()
    print(f"Confidence dağılımı kaydedildi: {conf_dist_path}")

    # ===== RAPOR JSON =====
    error_analysis_report = {
        "model_analyzed": MODEL_NAME,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "total_test_images": len(dataset),
        "overall_accuracy": round(overall_acc, 4),
        "average_confidence": round(avg_conf, 4),
        "total_flagged_examples": len(error_log),
        "total_wrong_predictions": sum(1 for e in error_log if e["is_wrong_prediction"]),
        "total_low_confidence_correct": sum(1 for e in error_log if not e["is_wrong_prediction"] and e["is_low_confidence"]),
        "class_wise_metrics": class_metrics,
        "most_confused_pairs": dict(sorted(confusion_pairs.items(), key=lambda item: item[1], reverse=True)),
        "detailed_errors": error_log
    }

    report_path = os.path.join(REPORTS_DIR, "error_analysis_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(error_analysis_report, f, indent=4, ensure_ascii=False)
        
    print(f"\n{'=' * 60}")
    print(f"Hata analizi tamamlandı!")
    print(f"Rapor: {report_path}")
    print(f"Hard examples: {HARD_EXAMPLES_DIR}")
    print(f"{'=' * 60}")
    
    print(f"\nToplam Flaglenen Zor Örnek: {len(error_log)}")
    print(f"  - Yanlış tahmin: {error_analysis_report['total_wrong_predictions']}")
    print(f"  - Doğru ama düşük güvenli: {error_analysis_report['total_low_confidence_correct']}")
    
    if confusion_pairs:
        print("\nEn Çok Karışan Sınıf Çiftleri:")
        for pair, count in error_analysis_report["most_confused_pairs"].items():
            print(f"  {pair}: {count} kez")
    
    # Hangi sınıflar zayıf?
    print("\n⚠️  ZAYIF SINIFLAR (F1 < 0.70):")
    weak_classes = [cls for cls, m in class_metrics.items() if m["f1"] < 0.70]
    if weak_classes:
        for cls in weak_classes:
            m = class_metrics[cls]
            print(f"  {cls}: F1={m['f1']}, Precision={m['precision']}, Recall={m['recall']}")
    else:
        print("  Tüm sınıflar F1 >= 0.70")
    
    return error_analysis_report


if __name__ == "__main__":
    analyze_errors()
