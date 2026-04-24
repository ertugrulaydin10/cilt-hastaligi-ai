import os
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import datasets, transforms
import torch

def get_dataloaders(data_dir=None, batch_size=32, train_split=0.8, num_samples=None):
    if data_dir is None:
        # Varsayılan olarak projenin ana dizinindeki 'dataset' klasörünü kullan
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base_dir, "dataset")

    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        raise FileNotFoundError(f"'{data_dir}' klasörü bulunamadı! Yeni oluşturuldu. Lütfen bu klasörün içine sınıfları temsil eden alt klasörler oluşturun (Örn: Iyi_Huylu, Kotu_Huylu) ve resimleri içlerine atın.")

    # Veri artırma (Data augmentation) ve normalizasyon
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Sadece boyutlandırma ve normalizasyon (Validation için)
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print(f"Veriler okunuyor: {data_dir}")
    
    try:
        # Tüm veri setini yükle
        full_dataset = datasets.ImageFolder(root=data_dir)
    except FileNotFoundError:
        raise FileNotFoundError(f"'{data_dir}' içinde sınıf klasörleri bulunamadı. Lütfen resimleri direkt buraya değil, sınıf adını taşıyan alt klasörlere koyun (Örn: dataset/Kanserli/1.jpg).")

    class_names = full_dataset.classes
    if len(class_names) == 0:
        raise ValueError(f"'{data_dir}' içinde sınıf alt klasörleri bulunamadı. Lütfen 'dataset/Iyi_Huylu' gibi klasörler açın.")
        
    print(f"Bulunan Sınıflar: {class_names}")
    print(f"Toplam Görüntü Sayısı: {len(full_dataset)}")

    # Eğer çok fazla veri varsa ve hızlı test isteniyorsa
    if num_samples is not None and num_samples < len(full_dataset):
        print(f"Hızlı deneme için rastgele {num_samples} örnek seçiliyor...")
        indices = torch.randperm(len(full_dataset))[:num_samples].tolist()
        full_dataset = Subset(full_dataset, indices)

    # Train/Val ayırımı (%80 Eğitim, %20 Doğrulama)
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

    # Subset üzerine transform uygulayabilmek için sarmalayıcı sınıf
    class TransformWrapper(Dataset):
        def __init__(self, subset, transform=None):
            self.subset = subset
            self.transform = transform
            
        def __getitem__(self, index):
            # Eğer subset bir Subset nesnesi ise, (image, label) döner
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y
            
        def __len__(self):
            return len(self.subset)

    train_dataset = TransformWrapper(train_subset, transform=train_transforms)
    val_dataset = TransformWrapper(val_subset, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Eğitim Seti (Train): {train_size} resim")
    print(f"Doğrulama Seti (Val): {val_size} resim")

    return train_loader, val_loader, class_names

if __name__ == "__main__":
    try:
        train_loader, val_loader, classes = get_dataloaders(batch_size=16)
        print(f"Train loader batch sayısı: {len(train_loader)}")
        print(f"Val loader batch sayısı: {len(val_loader)}")
        for images, labels in train_loader:
            print(f"Örnek batch boyutu (görüntü): {images.shape}")
            print(f"Örnek batch boyutu (etiket): {labels.shape}")
            break
    except Exception as e:
        print(f"Hata: {e}")
