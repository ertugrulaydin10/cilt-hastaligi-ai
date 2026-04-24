import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from tqdm import tqdm

DATA_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data"
REPORTS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\reports\outputs"
MODELS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\models"

# Hyperparameters for Robust Fine-Tuning
BATCH_SIZE = 16
EPOCHS = 15  # EfficientNet-B0 fine-tuning için optimal (early stopping ile yönetilir)
LEARNING_RATE = 0.0001  # Fine-tuning için düşük LR
EARLY_STOPPING_PATIENCE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_class_weights(dataset):
    targets = dataset.targets
    classes = np.unique(targets)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=targets)
    return torch.tensor(weights, dtype=torch.float).to(DEVICE)

def train_robust():
    print("Gerçek Dünya Dayanıklılığı için Robust Fine-Tuning Başlıyor...")
    
    # 1. Geliştirilmiş Augmentation (Aşırıya kaçmadan)
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), # Lezyonu merkeze alma / hafif zoom
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20), # Mobil telefon eğikliği
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10), # Perspektif / Framing değişimi
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2), # Farklı ışık koşulları
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))], p=0.3), # Hafif bulanıklık (titreme vs.)
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)), # CenterCrop yerine direkt Resize (Lezyon kenarda kalsa bile kaybolmaz)
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
                      for x in ['train', 'val', 'test']}
    
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == 'train'), num_workers=2)
                   for x in ['train', 'val', 'test']}
    
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    print(f"Classes: {class_names}")
    
    # Class Imbalance Çözümü: Ağırlıklı Kayıp Fonksiyonu
    class_weights = get_class_weights(image_datasets['train'])
    print(f"Class Weights applied: {class_weights}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Önceki modeli yükle ve üstüne fine-tune et
    model = models.efficientnet_b0(pretrained=False)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    prev_model_path = os.path.join(MODELS_DIR, 'best_classifier.pth')
    if os.path.exists(prev_model_path):
        model.load_state_dict(torch.load(prev_model_path))
        print("Önceki ağırlıklar yüklendi, üzerine fine-tuning yapılacak.")
    else:
        print("Uyarı: Önceki model bulunamadı, sıfırdan pre-trained ile başlanıyor.")
        model = models.efficientnet_b0(pretrained=True)
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        
    model = model.to(DEVICE)
    
    # Sadece Classifier'ı değil, tüm ağı (fakat düşük LR ile) eğitiyoruz (Gerçek Fine-tuning)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) # Regularization
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch+1}/{EPOCHS}')
        print('-' * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()
                
            running_loss = 0.0
            running_corrects = 0
            
            for inputs, labels in tqdm(dataloaders[phase], desc=phase.upper()):
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                
                optimizer.zero_grad()
                
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])
            
            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'val':
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'robust_classifier.pth'))
                    print("Yeni EN İYİ model kaydedildi (Robust)!")
                    patience_counter = 0
                else:
                    patience_counter += 1
                    
        # Early Stopping Kontrolü
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping tetiklendi! Model {EARLY_STOPPING_PATIENCE} epoch boyunca iyileşmedi.")
            break
            
    print("\nEğitim tamamlandı. Test seti üzerinde değerlendirme yapılıyor...")
    
    # ===== TEST SETİ DEĞERLENDİRME =====
    # En iyi modeli yükle
    best_model_path = os.path.join(MODELS_DIR, 'robust_classifier.pth')
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloaders['test'], desc="TEST"):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    
    test_acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    
    print(f"\n{'=' * 50}")
    print(f"TEST SONUÇLARI")
    print(f"{'=' * 50}")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Robust Fine-Tuning')
    plt.ylabel('Gerçek Sınıf')
    plt.xlabel('Tahmin Edilen Sınıf')
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    
    # Metrics JSON kaydet (rapor üretimi için)
    metrics = {
        "accuracy": round(test_acc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "classes": class_names,
        "epochs_trained": epoch + 1,
        "model_file": "robust_classifier.pth"
    }
    metrics_path = os.path.join(REPORTS_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    
    print(f"\nMetrikler kaydedildi: {metrics_path}")
    print(f"Confusion matrix kaydedildi: {cm_path}")

if __name__ == '__main__':
    train_robust()

