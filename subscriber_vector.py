import os
import time
import pika
import json
import uuid
from urllib.parse import unquote, urlparse
from minio import Minio
from minio.error import S3Error
from PIL import Image
import facenet_utils
import psycopg2
from dotenv import load_dotenv
from scene_classifier import extract_image_metadata

load_dotenv()


MQ_USER = os.getenv("MQ_USER")
MQ_PASSWORD = os.getenv("MQ_PASSWORD")
MQ_HOST = os.getenv("MQ_HOST")
MQ_PORT = os.getenv("MQ_PORT")

credentials = pika.PlainCredentials(MQ_USER, MQ_PASSWORD)
connection_params = pika.ConnectionParameters(
    host=MQ_HOST,
    port=MQ_PORT,
    virtual_host='/',
    credentials=credentials,
    heartbeat=10000,
    blocked_connection_timeout=10800
)
connection = pika.BlockingConnection(connection_params)
channel = connection.channel()
thumbnail_size = (150, 150)


channel.queue_declare(queue='vectordb_queue', durable=True)

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_SECURE = os.getenv("MINIO_SECURE")
MINIO_BUCKET = os.getenv("MINIO_BUCKET")

minio_client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=MINIO_SECURE
)


def is_valid_url(url):
    parsed = urlparse(url)
    return parsed.scheme in ["http", "https"] and parsed.netloc.endswith(
        "mum-objectstore.e2enetworks.net"
    )


def download_minio_file(url: str):
    temp_path = None
    try:
        url = unquote(url.strip().strip("'\""))
        parsed = urlparse(url)
        if not parsed.path:
            raise ValueError("No path in URL")

        # ✅ Build base key (no replacement yet)
        full_key = parsed.path.lstrip("/")
        if parsed.params:
            full_key = f"{full_key};{parsed.params}"

        original_filename = os.path.basename(full_key) or "unknown.jpg"
        os.makedirs("/tmp/faces", exist_ok=True)
        temp_path = f"/tmp/faces/{uuid.uuid4()}_{int(time.time())}.jpg"

        stat = None
        chosen_key = None
        try_keys = [full_key]

        if ';' in full_key:
            try_keys.append(full_key.replace(';', '_'))

        for key_variant in try_keys:
            print(f"🔍 Trying primary object key: {key_variant}")
            try:
                stat = minio_client.stat_object(MINIO_BUCKET, key_variant)
                chosen_key = key_variant
                print(f"✅ Found exact object → {key_variant} ({stat.size} bytes)")
                break
            except S3Error as e:
                if e.code != "NoSuchKey":
                    print(f"MinIO error: {e}")

        minio_client.fget_object(MINIO_BUCKET, chosen_key, temp_path)

        if not os.path.exists(temp_path) or os.path.getsize(temp_path) != stat.size:
            raise Exception(f"Corrupt download: size mismatch ({os.path.getsize(temp_path)} != {stat.size})")

        print(f"Downloaded: {temp_path} ← {chosen_key}")
        return temp_path
    
    except Exception as e:
        print(f"Failed to download: {e}")
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                print(f"🗑️ Deleted temp file: {temp_path}")
            except:
                pass
        return None

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )

def extract_face_embedding(image, image_id, metadata):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        with open(image, "rb") as file:
            image_bytes = file.read()
        embedding_results = facenet_utils.extract_embeddings(image_bytes)

        if not embedding_results:
            print(f"⚠️ No faces detected for image {image_id}")
            cursor.close()
            conn.close()
            return False

        for emb in embedding_results:
            cursor.execute(
                """
                INSERT INTO face (image_id, embedding, metadata)
                VALUES (%s, %s, %s)
                """,
                (
                    image_id,
                    emb.tolist(),
                    json.dumps(metadata) if metadata else None,
                ),
            )

        conn.commit()
        cursor.close()
        conn.close()
        print(f"✅ Inserted {len(embedding_results)} embeddings for image {image_id}")
        os.remove(image)
        print(f"🗑️✅ Deleted temp file: {image}")
        return True

    except Exception as e:
        print(f"❌ Failed to insert embeddings: {e}")
        return False
    
def callback(ch, method, properties, body):
    try:
        data = json.loads(body)
        image_id = data.get("Id")
        url = data.get("ImageURL")
        type_id = data.get("TypeId")

        print(f"\n📩 Received message for image_id={image_id}, type_id={type_id}")

        
        if type_id != 1:
            print(f"🚫 Skipping image_id={image_id} because TypeId={type_id}")
            ch.basic_ack(delivery_tag=method.delivery_tag)
            return

        if not url or not is_valid_url(url):
            print(f"❌ Invalid or missing URL: {url}")
            # ch.basic_ack(delivery_tag=method.delivery_tag)
            return

        image = download_minio_file(url)
        if not image:
            print(f"⚠️ Skipping {url}, file not downloaded")
            _retry_or_skip(ch, method, properties, body, method.delivery_tag)
            return

        metadata = extract_image_metadata(image)
        success = extract_face_embedding(image, image_id, metadata.get("PlaceName"))

        if success:
            print("✅ Success")
            ch.basic_ack(delivery_tag=method.delivery_tag)  
        else:
            _retry_or_skip(ch, method, properties, body, method.delivery_tag)

    except Exception as e:
        print(f"💥 Unexpected error: {e}")
        _retry_or_skip(ch, method, properties, body, method.delivery_tag)

def _retry_or_skip(ch, method, properties, body, delivery_tag):
    try:
        headers = properties.headers or {}
        retries = headers.get("x-retry", 0)

        if retries < 1:
            new_props = pika.BasicProperties(
                headers={"x-retry": retries + 1},
                delivery_mode=2,  
            )
            ch.basic_publish(
                exchange="",
                routing_key="vectordb_queue",
                body=body,
                properties=new_props,
            )
            print("🔄 Retrying message once...")
        else:
            print("🚫 Skipping message after retry failure.")

    except Exception as e:
        print(f"❌ Retry handler failed: {e}")



channel.basic_consume(queue="vectordb_queue", on_message_callback=callback)

print(" [*] Waiting for messages. Press CTRL+C to stop.")
try:
    channel.start_consuming()
except KeyboardInterrupt:
    print("👋 Stopping consumer...")
    channel.stop_consuming()
    connection.close()







