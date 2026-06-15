from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel
import psycopg2
from dotenv import load_dotenv
import facenet_utils_insightface as facenet_utils
import os
import base64
import math

router = APIRouter()
load_dotenv()

COSINE_THRESHOLD = float(os.getenv("COSINE_THRESHOLD"))


# -----------------------------
# Request model
# -----------------------------
class FaceSearchRequest(BaseModel):
    image_base64: str


# -----------------------------
# API
# -----------------------------
@router.post("/faces/search")
async def find_face_embedding(
    body: FaceSearchRequest,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, enum=[10, 30, 50])
):
    try:
        # ---- decode base64 ----
        try:
            image_bytes = base64.b64decode(body.image_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 image")

        # ---- extract embeddings ----
        embeddings = facenet_utils.extract_embeddings(image_bytes)
        if not embeddings:
            return {
                "page": page,
                "page_size": page_size,
                "total_result_count": 0,
                "total_result_pages": 0,
                "has_next": False,
                "next_page": None,
                "matches": []
            }

        conn = get_db_connection()
        cur = conn.cursor()

        # -----------------------------
        # Build base dataset (ALL results, UNIQUE, ORDERABLE)
        # -----------------------------
        union_parts = []
        params = []

        for emb in embeddings:
            union_parts.append("""
                SELECT image_id,
                       face_embadding <=> %s::vector AS distance
                FROM new_face_embaddings
                WHERE face_embadding <=> %s::vector < %s
            """)
            emb_list = emb.tolist()
            params.extend([emb_list, emb_list, COSINE_THRESHOLD])

        union_sql = " UNION ALL ".join(union_parts)

        base_sql = f"""
            SELECT image_id, MIN(distance) AS best_distance
            FROM ({union_sql}) all_faces
            GROUP BY image_id
        """

        # -----------------------------
        # 1️⃣ TOTAL COUNT (on full set)
        # -----------------------------
        count_query = f"SELECT COUNT(*) FROM ({base_sql}) final_set"
        cur.execute(count_query, tuple(params))
        total_count = cur.fetchone()[0]

        total_pages = math.ceil(total_count / page_size) if total_count else 0

        # -----------------------------
        # 2️⃣ PAGE DATA (same full set)
        # -----------------------------
        offset = (page - 1) * page_size

        data_query = f"""
            SELECT image_id, best_distance
            FROM ({base_sql}) final_set
            ORDER BY best_distance ASC, image_id ASC
            LIMIT %s OFFSET %s
        """

        cur.execute(data_query, tuple(params + [page_size, offset]))
        rows = cur.fetchall()

        cur.close()
        conn.close()

        has_next = page < total_pages

        return {
            "page": page,
            "page_size": page_size,
            "total_result_count": total_count,
            "total_result_pages": total_pages,
            "has_next": has_next,
            "next_page": page + 1 if has_next else None,
            "matches": [
                {"image_id": r[0], "distance": float(r[1])}
                for r in rows
            ]
        }

    except Exception as e:
        print("Face search failed:", e)
        return {"error": str(e)}


# -----------------------------
# DB
# -----------------------------
def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )
