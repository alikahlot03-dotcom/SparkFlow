
import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")

BUCKET_NAME = "sparkflow-files"
MAX_FILE_SIZE = 50 * 1024 * 1024


def get_supabase_client() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("Supabase credentials are missing.")

    return create_client(SUPABASE_URL, SUPABASE_KEY)


def save_processed_file(df, original_format):
    """Save a Spark DataFrame using its original file format."""

    output_dir = Path("data/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    file_id = uuid.uuid4().hex
    temp_dir = output_dir / f"temp_{file_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{file_id}.{original_format}"

    try:
        if original_format == "csv":
            df.coalesce(1).write.mode("overwrite").option(
                "header", True
            ).csv(str(temp_dir))

        elif original_format == "json":
            df.coalesce(1).write.mode("overwrite").json(str(temp_dir))

        elif original_format == "parquet":
            df.coalesce(1).write.mode("overwrite").parquet(str(temp_dir))

        else:
            raise ValueError("Unsupported output format.")

        if original_format == "parquet":
            part_files = list(temp_dir.glob("part-*.parquet"))
        else:
            part_files = list(temp_dir.glob("part-*"))

        if not part_files:
            raise RuntimeError("Spark did not generate an output file.")

        shutil.move(str(part_files[0]), str(output_path))

        return str(output_path)

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def upload_file_to_supabase(file_path):
    """Upload a processed file to Supabase Storage."""

    file_path = Path(file_path)

    file_size = file_path.stat().st_size

    if file_size > MAX_FILE_SIZE:
        raise ValueError(
            "Output file exceeds the 50 MB bucket limit."
        )

    extension = file_path.suffix.lower()

    content_types = {
        ".csv": "text/csv",
        ".json": "application/json",
        ".parquet": "application/octet-stream",
    }

    client = get_supabase_client()

    remote_path = f"outputs/{file_path.name}"

    with open(file_path, "rb") as file:
        client.storage.from_(BUCKET_NAME).upload(
            path=remote_path,
            file=file,
            file_options={
                "content-type": content_types[extension],
                "upsert": "true",
            },
        )

    return remote_path


def get_download_url(remote_path):
    """Create a temporary download URL for a private file."""

    client = get_supabase_client()

    response = client.storage.from_(BUCKET_NAME).create_signed_url(
        remote_path, 3600
    )

    return response["signedURL"]
