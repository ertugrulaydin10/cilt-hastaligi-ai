import os
import glob
from collections import defaultdict
import yaml
import json

# YOLO dataset path
DATASET_PATH = os.path.join("..", "dataset", "skin diseases.v1i.yolov8")

def analyze():
    yaml_path = os.path.join(DATASET_PATH, "data.yaml")
    with open(yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
        
    class_names = data_yaml['names']
    num_classes = data_yaml['nc']
    
    splits = ['train', 'valid', 'test']
    
    stats = {
        split: defaultdict(int) for split in splits
    }
    
    total_images = {split: 0 for split in splits}
    
    for split in splits:
        labels_dir = os.path.join(DATASET_PATH, split, "labels")
        if not os.path.exists(labels_dir):
            continue
            
        txt_files = glob.glob(os.path.join(labels_dir, "*.txt"))
        total_images[split] = len(txt_files)
        
        for txt in txt_files:
            with open(txt, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        class_id = int(parts[0])
                        stats[split][class_names[class_id]] += 1
                        
    # Combine and print stats
    overall_stats = defaultdict(int)
    for split in splits:
        for c, count in stats[split].items():
            overall_stats[c] += count
            
    analysis_result = {
        "classes": class_names,
        "splits_image_count": total_images,
        "class_distribution_overall": dict(overall_stats),
        "class_distribution_by_split": {split: dict(stats[split]) for split in splits}
    }
    
    os.makedirs(os.path.join("..", "docs"), exist_ok=True)
    with open(os.path.join("..", "docs", "dataset_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis_result, f, indent=4, ensure_ascii=False)
        
    print("ANALİZ SONUÇLARI:")
    print(f"Toplam Sınıf Sayısı: {num_classes}")
    print(f"Sınıflar: {class_names}")
    print("\nBölümlere Göre Görüntü Sayısı:")
    for split, count in total_images.items():
        print(f"  - {split}: {count}")
        
    print("\nGenel Sınıf Dağılımı (Kutu/Etiket Sayısı):")
    for c, count in overall_stats.items():
        print(f"  - {c}: {count}")

if __name__ == "__main__":
    analyze()
