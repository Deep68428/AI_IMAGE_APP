import os
import json
import time
import pika
from minio import Minio
from minio.error import S3Error
from PIL import Image
import boto3
import uuid
from dotenv import load_dotenv

from urllib.parse import urlparse, unquote
import hashlib
 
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
    blocked_connection_timeout=10800,
            )
 
thumbnail_size = (200,160)
 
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
 
s3_client = boto3.client(
    's3',
    region_name=os.getenv("S3_REGION"),
    endpoint_url=os.getenv("S3_ENDPOINT"),
    aws_access_key_id=os.getenv("SPACES_KEY"),
    aws_secret_access_key=os.getenv("SPACES_SECRET")
)
 
S3_BUCKET = os.getenv("S3_BUCKET")
 
def is_valid_url(url):
    return url and url.startswith(("http://", "https://"))

 
def create_thumbnail(img_path, thumb_path):
    try:
        if not os.path.exists(img_path):
            print(f"❌ Image not found: {img_path}")
            return None

        img = Image.open(img_path)
        img.thumbnail(thumbnail_size)

        ext = os.path.splitext(thumb_path)[1].lower()
        if ext in [".jpg", ".jpeg"]:
            if img.mode in ("RGBA", "LA"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1])
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

        img.save(thumb_path)
        return thumb_path

    except Exception as e:
        print(f"❌ Failed to create thumbnail: {e}")
        return None
 
 
 
 
def safe_filename(original_name, max_length=100):
 
    base, ext = os.path.splitext(original_name)
 
    digest = hashlib.md5(base.encode("utf-8")).hexdigest()
 
    safe_base = base[:40]
    safe_name = f"{safe_base}_{digest}{ext}"
 
    return safe_name[:max_length]
 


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
        return temp_path, original_filename

    except Exception as e:
        print(f"Failed to download: {e}")
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
                print(f"🗑️ Deleted temp file: {temp_path}")
            except:
                pass
        return None, None

 
 
def upload_to_s3(image_path, thumbnail_name):
    try:
        if not os.path.exists(image_path):
            print(f"❌ File missing, cannot upload: {image_path}")
            return False
 
        s3_client.upload_file(
            image_path,
            S3_BUCKET,
            thumbnail_name,
            ExtraArgs={"ACL": "public-read"}
        )
        print(f"☁️ Uploaded: {thumbnail_name} (public)")
        return True
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        return False
 
 
def stream_mp4_minio_to_do(minio_client, minio_bucket, minio_url, do_bucket, do_key):
    try:
        parsed = urlparse(minio_url)
        path = parsed.path.lstrip("/")
        response = minio_client.get_object(minio_bucket, path)
        
        s3_client.upload_fileobj(
            Fileobj=response,
            Bucket=do_bucket,
            Key=do_key
        )
        
        print(f"✅ Transferred MP4 {path} to DigitalOcean as {do_key}")
        
        response.close()
        response.release_conn()
        return True
    except Exception as e:
        print(f"❌ Failed to stream MP4: {e}")
        return False
    
def get_filename_from_url(url):
    parsed = urlparse(url)
    return os.path.basename(parsed.path)
 
def callback(ch, method, properties, body):
    retry_count = properties.headers.get("x-retry", 0) if properties.headers else 0
    upload_key = None
    original_filename = None
 
    try:
        data = json.loads(body)
        url = data.get("ImageURL")
        msg_id = data.get("Id")
        type_id = data.get("TypeId")
        thumbnail_name = data.get("ThumbnailName", "")
 
        print(f"\nReceived message (Retry={retry_count}): {data}")
 
        if not is_valid_url(url):
            raise ValueError(f"Invalid URL: {url}")
 
        if type_id == 1:
            result = download_minio_file(url)
            if not result:
                raise Exception("Download failed")
            local_path, original_filename = result

            thumb_path = create_thumbnail(local_path, f"/tmp/{thumbnail_name}")
            if not thumb_path:
                raise Exception("Thumbnail creation failed")

            upload_key = thumbnail_name
            if not upload_to_s3(thumb_path, upload_key):
                raise Exception("Thumbnail upload failed")

            for p in (local_path, thumb_path):
                if os.path.exists(p):
                    os.remove(p)
                    print(f"🗑️✅ Deleted temp file: {p}")
            print(f"✅ Successfully processed thumbnail: {upload_key}")
            ch.basic_ack(delivery_tag=method.delivery_tag)

        else:
            if not url.lower().endswith(".mp4"):
                raise ValueError(f"Unsupported file type: {url}")

            original_filename = get_filename_from_url(url)
            upload_key = original_filename

            success = stream_mp4_minio_to_do(
                minio_client, MINIO_BUCKET, url, S3_BUCKET, upload_key
            )
            if not success:
                raise Exception("MP4 streaming failed")
            print(f"✅ Successfully streamed video: {upload_key}")
 
        # ACK
            ch.basic_ack(delivery_tag=method.delivery_tag)
 
    except Exception as e:
        print(f"Error in processing: {e}")
        if not ch.is_open:
            return
 
        if retry_count < 1:
            print("Retrying message once...")
            headers = (properties.headers or {}).copy()
            headers["x-retry"] = retry_count + 1
            try:
                ch.basic_publish(
                    exchange='',
                    routing_key=method.routing_key,
                    body=body,
                    properties=pika.BasicProperties(
                        headers=headers,
                        delivery_mode=2,
                    ),
                )
            except Exception as pub_err:
                print(f"Failed to re‑publish: {pub_err}")
        else:
            print("Skipping after 1 retry")
 
 
def start_consumer():
    while True:
        try:
            connection = pika.BlockingConnection(connection_params)
            channel = connection.channel()
            channel.queue_declare(queue="thumbnail_queue", durable=True)
 
            channel.basic_consume(
                queue="thumbnail_queue",
                on_message_callback=callback,
                auto_ack=False
            )
            print(" [*] Waiting for messages. Press CTRL+C to stop.")
            channel.start_consuming()
 
        except Exception as e:
            print(f"💥 Consumer crashed: {e}, restarting in 5s...")
            time.sleep(5)
 
if __name__ == "__main__":
    start_consumer()