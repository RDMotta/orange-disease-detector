# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Preparação de Dados
# MAGIC Pipeline de ingestão e organização do dataset de doenças de laranja.

# COMMAND ----------

# MAGIC %pip install torch==2.3.0 torchvision==0.18.0 timm==0.9.16 mlflow==2.13.0 Pillow==10.3.0 numpy==1.26.4 pandas==2.2.2

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import mlflow
import os
import shutil
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit

# COMMAND ----------

# Widget parameters
dbutils.widgets.text("catalog", "orange_disease_catalog", "Unity Catalog")
dbutils.widgets.text("schema", "orange_disease_schema", "Schema")
dbutils.widgets.text("dataset_path", "/dbfs/FileStore/citrus_disease_dataset", "Dataset Path (DBFS)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
dataset_path = dbutils.widgets.get("dataset_path")

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Dataset path: {dataset_path}")

# COMMAND ----------

# Create catalog and schema if they don't exist
spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
print(f"Catalog '{catalog}' and schema '{schema}' are ready.")

# COMMAND ----------

# Set up MLflow experiment
mlflow.set_tracking_uri("databricks")
experiment_name = f"/Users/{spark.sql('SELECT current_user()').collect()[0][0]}/orange-disease-detector"
mlflow.set_experiment(experiment_name)
print(f"MLflow experiment: {experiment_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verificar Dataset
# MAGIC O dataset deve estar no path configurado com a seguinte estrutura:
# MAGIC ```
# MAGIC /dbfs/FileStore/citrus_disease_dataset/
# MAGIC   healthy/
# MAGIC   citrus_canker/
# MAGIC   greening_hlb/
# MAGIC   brown_spot/
# MAGIC   melanose/
# MAGIC   phytophthora_gummosis/
# MAGIC ```

# COMMAND ----------

DISEASE_LABELS = [
    "healthy",
    "citrus_canker",
    "greening_hlb",
    "brown_spot",
    "melanose",
    "phytophthora_gummosis",
]

dataset_root = Path(dataset_path)
if not dataset_root.exists():
    print(f"⚠️  Dataset path {dataset_path} does not exist.")
    print("Creating sample directory structure for demonstration purposes.")
    for label in DISEASE_LABELS:
        (dataset_root / label).mkdir(parents=True, exist_ok=True)
    print("Directory structure created. Please upload images to each subdirectory.")
else:
    print(f"✅ Dataset path exists: {dataset_path}")
    for label in DISEASE_LABELS:
        class_dir = dataset_root / label
        if class_dir.exists():
            count = len(list(class_dir.glob("*.[jJpP]*")))
            print(f"  {label}: {count} images")
        else:
            print(f"  ⚠️  {label}: directory not found")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Catalogar imagens em Delta Table

# COMMAND ----------

import pandas as pd
from PIL import Image
import io

records = []
for label_idx, label in enumerate(DISEASE_LABELS):
    class_dir = dataset_root / label
    if not class_dir.exists():
        continue
    for img_path in class_dir.glob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                img_format = img.format or "UNKNOWN"
        except Exception:
            continue
        records.append(
            {
                "file_path": str(img_path),
                "label": label,
                "label_idx": label_idx,
                "width": width,
                "height": height,
                "format": img_format,
                "split": "unassigned",
            }
        )

print(f"Total images catalogued: {len(records)}")

# COMMAND ----------

# Assign train/val/test splits (70/15/15)
import numpy as np

rng = np.random.default_rng(42)
df_records = pd.DataFrame(records)

if len(df_records) > 0:
    perm = rng.permutation(len(df_records))
    n_train = int(len(df_records) * 0.70)
    n_val = int(len(df_records) * 0.15)
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(df_records) - n_train - n_val)
    split_arr = [""] * len(df_records)
    for i, idx in enumerate(perm):
        split_arr[idx] = splits[i]
    df_records["split"] = split_arr

    print("Split distribution:")
    print(df_records["split"].value_counts())
    print("\nClass distribution:")
    print(df_records["label"].value_counts())

# COMMAND ----------

# Write metadata to Delta table in Unity Catalog
if len(df_records) > 0:
    spark_df = spark.createDataFrame(df_records)
    table_name = f"{catalog}.{schema}.image_metadata"
    spark_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(table_name)
    print(f"✅ Metadata saved to Delta table: {table_name}")
    display(spark.table(table_name).groupBy("label", "split").count().orderBy("label", "split"))
else:
    print("⚠️  No images found. Skipping Delta table creation.")

# COMMAND ----------

# Log dataset statistics to MLflow
with mlflow.start_run(run_name="data_preparation"):
    mlflow.log_param("dataset_path", dataset_path)
    mlflow.log_param("catalog", catalog)
    mlflow.log_param("schema", schema)
    mlflow.log_param("num_classes", len(DISEASE_LABELS))
    mlflow.log_param("disease_labels", ",".join(DISEASE_LABELS))
    mlflow.log_metric("total_images", len(records))

    if len(df_records) > 0:
        for label in DISEASE_LABELS:
            count = len(df_records[df_records["label"] == label])
            mlflow.log_metric(f"count_{label}", count)

        for split in ["train", "val", "test"]:
            count = len(df_records[df_records["split"] == split])
            mlflow.log_metric(f"count_{split}", count)

    print("✅ Dataset statistics logged to MLflow.")

# COMMAND ----------

print("=" * 60)
print("✅ Data preparation complete!")
print(f"   Catalog: {catalog}")
print(f"   Schema:  {schema}")
print(f"   Total images: {len(records)}")
print("=" * 60)
