import os
import uuid

from pathlib import Path
from pyspark.sql import functions as F

from .spark_service import get_spark_session


def load_dataset(uploaded_file):
    """Save the uploaded file and read it using Spark."""

    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    extension = uploaded_file.name.split(".")[-1].lower()
    file_path = upload_dir / f"{uuid.uuid4().hex}.{extension}"

    file_path.write_bytes(uploaded_file.getbuffer())

    spark = get_spark_session()

    if extension == "csv":
        df = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .option("sep", ";")
            .csv(str(file_path))
        )

    elif extension == "json":
        df = spark.read.json(str(file_path))

    elif extension == "parquet":
        df = spark.read.parquet(str(file_path))

    else:
        raise ValueError("Unsupported file format.")

    return df, str(file_path)


def get_dataset_info(df, file_path):
    """Calculate basic dataset information using Spark."""

    total_rows = df.count()

    total_columns = len(df.columns)

    missing_expressions = [
        F.count(F.when(F.col(f"`{column.replace('`', '``')}`").isNull(), 1)).alias(
            f"missing_{index}"
        )
        for index, column in enumerate(df.columns)
    ]

    if missing_expressions:
        missing_result = df.select(*missing_expressions).first()
        missing_values = sum(missing_result)
    else:
        missing_values = 0

    duplicate_rows = total_rows - df.dropDuplicates().count()

    file_size = os.path.getsize(file_path) / 1024

    return {
        "rows": total_rows,
        "columns": total_columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "file_size": file_size,
    }


def get_dataset_preview(df, limit=10):
    """Return a preview of the dataset."""

    rows = df.limit(limit).collect()

    return [row.asDict() for row in rows]
