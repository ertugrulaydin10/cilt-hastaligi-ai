"""
Hard Example Fine-Tuning Pipeline

Bu script, error_analysis.py tarafından toplanan zor örnekleri (hard examples)
kullanarak mevcut modele ek fine-tuning uygular.

Strateji:
- Zor örnekler (yanlış tahmin edilen + düşük confidence'lı) normal train setine
  ağırlıklandırılmış olarak eklenir
- Düşük learning rate ile kısa süreli fine-tuning yapılır
- Early stopping ile overfit önlenir
"""
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm

DATA_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data"
HARD_EXAMPLES_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data\hard_examples_indomain"
MODELS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\models"
REPORTS_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\reports\outputs"

# Fine-tuning parametreleri - kasıtlı olarak düşük tutuldu
BATCH_SIZE = 16
EPOCHS = 10  # Kısa tutuyoruz, hard example focus
LEARNING_RATE = 0.00005  # Çok düşük LR: Mevcut bilgiyi korumak için
EARLY_STOPPING_PATIENCE = 3
HARD_EXAMPLE_WEIGHT = 3.0  # Zor örnekler normal örneklerden 3x daha fazla örneklenir
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_samples(dataset_dir):
    """Klasör yapısındaki örnek sayısını say"""
    count = 0
    if os.path.exists(dataset_dir):
        for cls_dir in os.listdir(dataset_dir):
            cls_path = os.path.join(dataset_dir, cls_dir)
            if os.path.isdir(cls_path):
                count += len([f for f in os.listdir(cls_path) if not f.startswith('.')])
    return count


def hard_example_finetune():
    print("=" * 60)
    print("HARD EXAMPLE FINE-TUNING PIPELINE")
    print("=" * 60)
    
    # Hard example sayısını kontrol et
    hard_count = count_samples(HARD_EXAMPLES_DIR)
    print(f"\nHard example sayısı: {hard_count}")
    
    if hard_count < 5:
        print("⚠️  Yeterli hard example bulunamadı (< 5).")
        print("Önce error_analysis.py çalıştırarak hard example toplayın.")
        return
    
    # Augmentation - mobil senaryoya uygun
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Ana train seti
    train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), val_transform)
    
    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Sınıflar: {class_names}")
    print(f"Ana train seti: {len(train_dataset)} örnek")
    
    # Hard examples dataset
    # Not: Hard examples klasör yapısı sınıf alt klasörleriyle oluşturulmuş
    # (error_analysis.py bunu yapar: hard_examples_indomain/ACK/, hard_examples_indomain/BCC/, vb.)
    try:
        hard_dataset = datasets.ImageFolder(HARD_EXAMPLES_DIR, train_transform)
        print(f"Hard example seti: {len(hard_dataset)} örnek")
        
        # Sınıf uyumunu kontrol et
        if hard_dataset.classes != class_names:
            print(f"⚠️  Hard example sınıfları ({hard_dataset.classes}) train seti sınıflarıyla ({class_names}) uyuşmuyor.")
            print("Sadece ana train seti ile devam ediliyor.")
            hard_dataset = None
    except Exception as e:
        print(f"⚠️  Hard example yüklenemedi: {e}")
        hard_dataset = None
    
    # Weighted Random Sampler ile hard examples'ı daha sık örnekle
    if hard_dataset is not None:
        combined_dataset = ConcatDataset([train_dataset, hard_dataset])
        
        # Ağırlıklar: Normal örnekler = 1.0, Hard örnekler = HARD_EXAMPLE_WEIGHT
        weights = [1.0] * len(train_dataset) + [HARD_EXAMPLE_WEIGHT] * len(hard_dataset)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(combined_dataset),
            replacement=True
        )
        
        train_loader = DataLoader(combined_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
        print(f"\nBirleştirilmiş train seti: {len(combined_dataset)} (hard örnekler {HARD_EXAMPLE_WEIGHT}x ağırlıklı)")
    else:
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model yükle (robust_classifier varsa onu, yoksa best_classifier'ı yükle)
    model = models.efficientnet_b0(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    model_load_path = os.path.join(MODELS_DIR, 'robust_classifier.pth')
    if not os.path.exists(model_load_path):
        model_load_path = os.path.join(MODELS_DIR, 'best_classifier.pth')
    
    if os.path.exists(model_load_path):
        model.load_state_dict(torch.load(model_load_path, map_location=DEVICE))
        print(f"\nModel yüklendi: {os.path.basename(model_load_path)}")
    else:
        print("⚠️  Önceki model bulunamadı. Pre-trained ile başlanıyor.")
        model = models.efficientnet_b0(weights='IMAGENET1K_V1')
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(DEVICE)
    
    # Class weights
    all_targets = train_dataset.targets
    classes_arr = np.unique(all_targets)
    class_weights_arr = compute_class_weight(class_weight='balanced', classes=classes_arr, y=all_targets)
    class_weights = torch.tensor(class_weights_arr, dtype=torch.float).to(DEVICE)
    print(f"Class Weights: {class_weights}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Sadece classifier ve son feature katmanlarını eğit, backbone'u dondur
    # Bu, hard example fine-tuning için daha güvenli bir strateji
    for param in model.features.parameters():
        param.requires_grad = False
    # Son 2 bloğu aç
    for param in model.features[-2:].parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Eğitilebilir parametreler: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float('inf')
    patience_counter = 0
    training_log = []
    
    print(f"\n{'=' * 60}")
    print(f"Fine-tuning başlıyor... (max {EPOCHS} epoch, patience={EARLY_STOPPING_PATIENCE})")
    print(f"{'=' * 60}")
    
    for epoch in range(EPOCHS):
        print(f'\nEpoch {epoch+1}/{EPOCHS}')
        print('-' * 30)
        
        # ===== TRAIN =====
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        for inputs, labels in tqdm(train_loader, desc="TRAIN"):
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
        
        train_loss = running_loss / total_samples
        train_acc = running_corrects.double() / total_samples
        
        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="VAL"):
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
        
        val_loss = val_loss / len(val_dataset)
        val_acc = val_corrects.double() / len(val_dataset)
        
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f'Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}')
        print(f'Val   Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  LR: {current_lr:.6f}')
        
        training_log.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(float(train_acc), 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(float(val_acc), 4),
            "lr": current_lr
        })
        
        # Best model kaydet
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(MODELS_DIR, 'robust_classifier.pth')
            torch.save(model.state_dict(), save_path)
            print(f"✅ Yeni en iyi model kaydedildi! (val_loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"⏳ İyileşme yok ({patience_counter}/{EARLY_STOPPING_PATIENCE})")
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n🛑 Early stopping! {EARLY_STOPPING_PATIENCE} epoch boyunca iyileşme olmadı.")
            break
    
    # Eğitim raporu kaydet
    report = {
        "pipeline": "hard_example_finetune",
        "model_base": os.path.basename(model_load_path),
        "hard_example_count": hard_count,
        "hard_example_weight": HARD_EXAMPLE_WEIGHT,
        "epochs_trained": len(training_log),
        "best_val_loss": round(best_val_loss, 4),
        "final_val_acc": training_log[-1]["val_acc"] if training_log else None,
        "training_log": training_log
    }
    
    report_path = os.path.join(REPORTS_DIR, "hard_example_finetune_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    
    print(f"\n{'=' * 60}")
    print(f"Fine-tuning tamamlandı!")
    print(f"Model: {os.path.join(MODELS_DIR, 'robust_classifier.pth')}")
    print(f"Rapor: {report_path}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    hard_example_finetune()
