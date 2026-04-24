import os
import shutil
import pandas as pd
import json
from sklearn.model_selection import GroupShuffleSplit
from collections import defaultdict
from tqdm import tqdm

DATASET_PATH = r"C:\tübitak_proje\cilt_hastaligi_projesi\dataset\zr7vgbcyr2-1"
CSV_PATH = os.path.join(DATASET_PATH, "metadata.csv")
IMAGES_DIRS = [
    os.path.join(DATASET_PATH, "images", "imgs_part_1", "imgs_part_1"),
    os.path.join(DATASET_PATH, "images", "imgs_part_2", "imgs_part_2"),
    os.path.join(DATASET_PATH, "images", "imgs_part_3", "imgs_part_3")
]

OUTPUT_DIR = r"C:\tübitak_proje\cilt_hastaligi_projesi\data"
SELECTED_CLASSES = ["BCC", "ACK", "NEV", "SEK"]

def find_image_path(img_id):
    for d in IMAGES_DIRS:
        p = os.path.join(d, img_id)
        if os.path.exists(p):
            return p
    return None

def prepare_data():
    print("Veri hazırlama işlemi başlıyor...")
    df = pd.read_csv(CSV_PATH)
    
    # 1. Seçilen 4 sınıfa göre filtreleme
    df = df[df['diagnostic'].isin(SELECTED_CLASSES)].copy()
    print(f"Seçilen sınıflar için toplam görüntü sayısı: {len(df)}")
    
    # 2. Sızıntıyı Önlemek İçin (Data Leakage) Patient ID bazlı gruplama
    # Hastaların aynı lezyonu/farklı açısı hem train hem testte olmamalı!
    gss = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42)
    
    train_idx, temp_idx = next(gss.split(df, groups=df['patient_id']))
    
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()
    
    # Kalan %30'luk kısmı Val (%15) ve Test (%15) olarak ikiye bölüyoruz (Yine patient_id ile)
    gss_val_test = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=42)
    val_idx, test_idx = next(gss_val_test.split(temp_df, groups=temp_df['patient_id']))
    
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    
    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }
    
    # 3. Klasör Yapısını Oluşturma ve Dosyaları Kopyalama
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
        
    split_stats = {}
    
    for split_name, split_df in splits.items():
        print(f"\n{split_name.upper()} seti kopyalanıyor...")
        split_stats[split_name] = defaultdict(int)
        
        for _, row in tqdm(split_df.iterrows(), total=len(split_df)):
            cls = row['diagnostic']
            img_id = row['img_id']
            
            src_path = find_image_path(img_id)
            if src_path is None:
                continue
                
            dest_dir = os.path.join(OUTPUT_DIR, split_name, cls)
            os.makedirs(dest_dir, exist_ok=True)
            
            dest_path = os.path.join(dest_dir, img_id)
            shutil.copy2(src_path, dest_path)
            
            split_stats[split_name][cls] += 1
            
    # 4. Raporlama
    report = {
        "train": dict(split_stats["train"]),
        "val": dict(split_stats["val"]),
        "test": dict(split_stats["test"])
    }
    
    docs_dir = r"C:\tübitak_proje\cilt_hastaligi_projesi\docs"
    os.makedirs(docs_dir, exist_ok=True)
    with open(os.path.join(docs_dir, "split_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print("\nVeri Hazırlama Tamamlandı!")
    print(f"Rapor şuraya kaydedildi: docs/split_report.json")
    print(json.dumps(report, indent=4))

if __name__ == "__main__":
    prepare_data()
