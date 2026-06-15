import os
import cv2
import numpy as np
from dotenv import load_dotenv
from insightface.app import FaceAnalysis

load_dotenv()

# ================= CONFIG =================

INSIGHTFACE_MODEL = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
DEVICE = os.getenv("INSIGHTFACE_DEVICE", "cuda")  # "cuda" or "cpu"

CTX_ID = 0 if DEVICE == "cuda" else -1

# ================= LOAD MODEL ONCE =================

face_app = FaceAnalysis(name=INSIGHTFACE_MODEL, providers=[
    "CUDAExecutionProvider" if DEVICE == "cuda" else "CPUExecutionProvider"
])

face_app.prepare(ctx_id=CTX_ID, det_size=(640, 640))


# ================= EMBEDDING FUNCTION =================

def extract_embeddings(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        print("❌ Failed to decode image.")
        return []

    try:
        faces = face_app.get(img)
    except Exception as e:
        print(f"❌ InsightFace error: {e}")
        return []

    extracted = []
    h_img, w_img = img.shape[:2]

    for face in faces:
        emb = face.embedding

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

        emb = emb / norm  # ✅ normalize (important for pgvector cosine / L2)

        # ---------------- FACE BOX ----------------
        box = face.bbox.astype(int)
        x1, y1, x2, y2 = box

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)

        cropped_face = img[y1:y2, x1:x2]
        if cropped_face.size == 0:
            print("⚠️ Cropped face is empty.")
            continue

        extracted.append(emb)

    print(f"✅ Extracted {len(extracted)} face embeddings.")
    return extracted
