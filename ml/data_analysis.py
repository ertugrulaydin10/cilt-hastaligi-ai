import os
import pandas as pd
import json

DATASET_PATH = r"C:\tübitak_proje\cilt_hastaligi_projesi\dataset\zr7vgbcyr2-1"
CSV_PATH = os.path.join(DATASET_PATH, "metadata.csv")
IMAGES_DIR = os.path.join(DATASET_PATH, "images")

def analyze_dataset():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return

    df = pd.read_csv(CSV_PATH)
    
    # Analyze 'diagnostic' column
    class_counts = df['diagnostic'].value_counts()
    
    total_images = len(df)
    
    print("===== VERİ SETİ ANALİZİ =====")
    print(f"Toplam Görüntü Sayısı: {total_images}")
    print("\nSınıf Dağılımları:")
    
    distribution_dict = {}
    for cls, count in class_counts.items():
        percentage = (count / total_images) * 100
        print(f" - {cls}: {count} örnek (%{percentage:.1f})")
        distribution_dict[cls] = int(count)
        
    # Checking if all image files exist
    existing_images = 0
    missing_images = 0
    for img_id in df['img_id']:
        if os.path.exists(os.path.join(IMAGES_DIR, img_id)):
            existing_images += 1
        else:
            missing_images += 1
            
    print(f"\nDosya Kontrolü:")
    print(f"Mevcut Görüntü Dosyası: {existing_images}")
    print(f"Eksik Görüntü Dosyası: {missing_images}")

    # Create docs directory and save JSON
    docs_dir = os.path.join("C:\\tübitak_proje\\cilt_hastaligi_projesi", "docs")
    os.makedirs(docs_dir, exist_ok=True)
    
    analysis_results = {
        "total_images": total_images,
        "existing_images": existing_images,
        "missing_images": missing_images,
        "class_distribution": distribution_dict
    }
    
    with open(os.path.join(docs_dir, "dataset_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis_results, f, indent=4)
        
    print(f"\nAnaliz sonuçları {os.path.join(docs_dir, 'dataset_analysis.json')} konumuna kaydedildi.")

if __name__ == "__main__":
    analyze_dataset()
