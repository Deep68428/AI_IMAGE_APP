import numpy as np
import os
import cv2
from deepface import DeepFace
from dotenv import load_dotenv
 
load_dotenv()
 
MODEL_NAME = os.getenv("MODEL_NAME")
DETECTOR_BACKEND = os.getenv("DETECTOR_BACKEND")
 
 
# Load model once
model = DeepFace.build_model(MODEL_NAME)
 
 
def extract_embeddings(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        print("❌ Failed to decode image.")
        return []
 
    try:
        results = DeepFace.represent(
            img_path=img,
            model_name=MODEL_NAME,
            # enforce_detection=True,
            enforce_detection=False,
            detector_backend=DETECTOR_BACKEND,
            align=True,
            # detect_multiple_faces=True
        )
    except Exception as e:
        print(f"❌ DeepFace error: {e}")
        return []
 
    extracted = []
    h_img, w_img = img.shape[:2]
 
    for res in results:
        emb = np.array(res.get("embedding"))
 
        
        if emb is None or emb.size == 0:
            print("❌ Empty embedding.")
            continue
        if np.isnan(emb).any():
            print("❌ NaN values in embedding.")
            continue
 
        norm = np.linalg.norm(emb)
        if norm == 0 or np.isnan(norm) or norm < 0.5:
            print(f"❌ Invalid norm: {norm}")
            continue
 
        emb = emb / norm  
 
        region = res.get("facial_area")
        if not region:
            print("⚠️ No facial area provided.")
            continue
 
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        x = max(0, x)
        y = max(0, y)
        w = min(w, w_img - x)
        h = min(h, h_img - y)
 
        cropped_face = img[y:y+h, x:x+w]
        if cropped_face.size == 0:
            print("⚠️ Cropped face is empty.")
            continue
 
        extracted.append(emb)
 
    print(f"✅ Extracted {len(extracted)} face embeddings.")
    return extracted
 
 
 