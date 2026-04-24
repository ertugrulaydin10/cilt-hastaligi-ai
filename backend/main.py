from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from PIL import Image, ImageFilter
import numpy as np
import io
import os

app = FastAPI(title="Cilt Hastalığı Ön Değerlendirme API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sınıflar, Model Yolu ve Eşik Değeri
CLASSES = ["ACK", "BCC", "NEV", "SEK"]
MODEL_PATH = os.path.join("..", "models", "robust_classifier.pth")
HARD_EXAMPLES_DIR = os.path.join("..", "data", "hard_examples_realworld")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))  # Gerçek dünya için ayarlanabilir eşik (önerilen 0.65)

os.makedirs(HARD_EXAMPLES_DIR, exist_ok=True)
model = None

# Ön İşleme Adımları
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def check_image_quality(image: Image.Image):
    gray = image.convert('L')
    edges = gray.filter(ImageFilter.FIND_EDGES)
    blur_score = np.var(np.array(edges))
    
    brightness = np.mean(np.array(gray))
    
    # Çok Uzak / Çok Yakın / Merkezleme kontrolü için kaba bir metrik
    # Merkez pikseller ile kenar piksellerin varyans farkı
    width, height = gray.size
    left, top, right, bottom = width//4, height//4, 3*width//4, 3*height//4
    center_crop = gray.crop((left, top, right, bottom))
    center_var = np.var(np.array(center_crop))
    full_var = np.var(np.array(gray))
    
    # Eğer merkezde yeterli kontrast/detay yoksa lezyon merkezde olmayabilir
    is_poor_centering = center_var < (full_var * 0.4) 

    return {
        "is_blurry": blur_score < 60.0,  # Eşiği biraz daha katılaştırdım
        "is_too_dark": brightness < 40.0,
        "is_too_bright": brightness > 230.0,
        "is_poor_centering": is_poor_centering,
        "blur_score": blur_score,
        "brightness": brightness,
        "center_var": center_var
    }

def predict_with_tta(image: Image.Image):
    """Test-Time Augmentation (TTA) ile daha sağlam tahmin - hafifletilmiş versiyon"""
    images = [
        image,  # Orijinal
        image.transpose(Image.FLIP_LEFT_RIGHT),  # Yatay çevrilmiş
    ]
    
    all_probs = []
    with torch.no_grad():
        for img in images:
            input_tensor = data_transform(img).unsqueeze(0).to(DEVICE)
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            all_probs.append(probs.cpu().numpy())
            
    # Ortalama olasılıkları al (TTA Average)
    avg_probs = np.mean(all_probs, axis=0)
    return avg_probs

@app.on_event("startup")
async def load_model():
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = models.efficientnet_b0(pretrained=False)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, len(CLASSES))
            
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model = model.to(DEVICE)
            model.eval()
            print(f"Model başarıyla yüklendi! ({DEVICE} üzerinde çalışıyor)")
        else:
            print("UYARI: Eğitilmiş model henüz bulunamadı. Lütfen eğitimin bitmesini bekleyin.")
    except Exception as e:
        print(f"Model yüklenirken hata oluştu: {e}")

@app.get("/health")
async def health_check():
    return {
        "status": "active", 
        "model_loaded": model is not None,
        "device": str(DEVICE)
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi veya eğitim devam ediyor.")
    
    try:
        # Görüntüyü Oku
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # 1. Görüntü Kalitesi Kontrolü
        quality = check_image_quality(image)
        if quality["is_blurry"] or quality["is_too_dark"] or quality["is_too_bright"] or quality["is_poor_centering"]:
            issues = []
            if quality["is_blurry"]: issues.append("bulanık")
            if quality["is_too_dark"]: issues.append("çok karanlık")
            if quality["is_too_bright"]: issues.append("aşırı parlak")
            if quality["is_poor_centering"]: issues.append("lezyon merkeze alınmamış veya çok uzak")
            
            issue_str = ", ".join(issues)
            return JSONResponse(content={
                "predicted_class": "Belirsiz",
                "confidence": 0.0,
                "top_predictions": [],
                "is_reliable": False,
                "medical_disclaimer": f"Görüntü reddedildi. Fotoğraf {issue_str}. Lütfen iyi ışıkta, lezyonu tam merkeze alarak net bir fotoğraf çekin."
            })
        
        # 2. TTA (Test-Time Augmentation) ile Tahmin
        scores = predict_with_tta(image)
        
        # Top-N Tahminleri Sırala
        predictions = []
        for i, score in enumerate(scores):
            predictions.append({
                "class": CLASSES[i],
                "score": round(float(score), 4)
            })
            
        # Puanlara göre büyükten küçüğe sırala
        predictions.sort(key=lambda x: x["score"], reverse=True)
        
        best_prediction = predictions[0]
        is_reliable = best_prediction["score"] >= CONFIDENCE_THRESHOLD
        
        # Eğer confidence düşükse bunu "hard_example" olarak kaydet
        if not is_reliable:
            try:
                import time
                filename = f"low_conf_{int(time.time())}.jpg"
                image.save(os.path.join(HARD_EXAMPLES_DIR, filename))
                with open(os.path.join(HARD_EXAMPLES_DIR, "log.txt"), "a") as log:
                    log.write(f"{filename} | Top Pred: {best_prediction['class']} ({best_prediction['score']:.2f})\n")
            except:
                pass
        
        if is_reliable:
            disclaimer = "Bu sonuç yalnızca ön değerlendirme amaçlıdır. Lütfen kesin tanı için bir doktora başvurunuz."
        else:
            disclaimer = "Sonuç güvenilir değil. Görüntü kalitesi analize uygun olmayabilir veya lezyon net değil. Lütfen daha iyi aydınlatılmış, net ve lezyonu merkeze alan yeni bir fotoğraf yükleyin."

        # Proje Kurallarına Uygun JSON Çıktısı
        return JSONResponse(content={
            "predicted_class": best_prediction["class"],
            "confidence": best_prediction["score"],
            "top_predictions": predictions,
            "is_reliable": is_reliable,
            "medical_disclaimer": disclaimer
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Görüntü işlenirken hata oluştu: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    import socket
    
    # Bilgisayarın yerel IP adresini bul
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        local_ip = "bilinmiyor"
    
    print("=" * 60)
    print("CİLT HASTALIĞI ÖN DEĞERLENDİRME API")
    print("=" * 60)
    print(f"Bilgisayar IP adresi: {local_ip}")
    print(f"API adresi: http://{local_ip}:8000")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print()
    print("📱 Mobil uygulamada bu IP'yi girin: " + local_ip)
    print("=" * 60)
    
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
