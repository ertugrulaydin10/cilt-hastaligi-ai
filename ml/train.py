import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd
from collections import Counter
import numpy as np

from data_loader import get_dataloaders

# Parametreler
EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.001

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz: {device}")

def train_model():
    # Veri yükleyiciler
    train_loader, val_loader, class_names = get_dataloaders(batch_size=BATCH_SIZE)
    num_classes = len(class_names)
    
    # Model oluşturma (Transfer Learning - MobileNetV2)
    print("MobileNetV2 modeli yükleniyor...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    
    # Tüm katmanları dondur, sadece son katmanı eğit
    for param in model.parameters():
        param.requires_grad = False
        
    # Sınıflandırıcıyı değiştir
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    model = model.to(device)
    
    # Sınıf dengesizliğini (imbalanced data) çözmek için ağırlık hesaplama
    print("Sınıf ağırlıkları hesaplanıyor...")
    all_train_labels = []
    for _, labels in train_loader:
        if isinstance(labels, list):
            all_train_labels.extend(labels)
        else:
            all_train_labels.extend(labels.tolist())
            
    label_counts = Counter(all_train_labels)
    total_samples = sum(label_counts.values())
    class_weights = []
    for i in range(num_classes):
        if label_counts[i] > 0:
            weight = total_samples / (num_classes * label_counts[i])
        else:
            weight = 0.0
        class_weights.append(weight)
        
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 10)
        
        # Training Phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for inputs, labels in tqdm(train_loader, desc="Eğitim"):
            inputs = inputs.to(device)
            # Eğer etiketler liste içindeyse int tensor yapalım (HF formatı farklı olabiliyor)
            if isinstance(labels, list):
                labels = torch.tensor(labels).to(device)
            else:
                labels = labels.to(device)
                
            optimizer.zero_grad()
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc.item())
        
        print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
        
        # Validation Phase
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Doğrulama"):
                inputs = inputs.to(device)
                if isinstance(labels, list):
                    labels = torch.tensor(labels).to(device)
                else:
                    labels = labels.to(device)
                    
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_epoch_loss = running_loss / len(val_loader.dataset)
        val_epoch_acc = running_corrects.double() / len(val_loader.dataset)
        
        val_losses.append(val_epoch_loss)
        val_accs.append(val_epoch_acc.item())
        
        print(f"Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}")
        
        # En iyi modeli kaydet
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), os.path.join("models", "best_model.pth"))
            
    # Eğitim sonrası tam değerlendirme (Son Epoch üzerinden metrikler)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    
    # Metrikleri kaydet
    metrics = {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "test_loss": round(val_losses[-1], 4),
        "epochs": EPOCHS,
        "classes": class_names
    }
    
    os.makedirs(os.path.join("..", "reports", "outputs"), exist_ok=True)
    with open(os.path.join("..", "reports", "outputs", "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
        
    print("\nModel eğitimi tamamlandı ve metrikler kaydedildi!")
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Tahmin Edilen')
    plt.ylabel('Gerçek')
    plt.title('Karmaşıklık Matrisi (Confusion Matrix)')
    plt.tight_layout()
    plt.savefig(os.path.join("..", "reports", "outputs", "confusion_matrix.png"))
    plt.close()
    
    # Eğitim Eğrileri (Loss ve Acc)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title('Kayıp (Loss) Grafiği')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.legend()
    plt.title('Doğruluk (Accuracy) Grafiği')
    
    plt.tight_layout()
    plt.savefig(os.path.join("..", "reports", "outputs", "training_curves.png"))
    plt.close()

if __name__ == "__main__":
    train_model()
