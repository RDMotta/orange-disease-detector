# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Avaliação do Modelo
# MAGIC Avalia o modelo treinado no conjunto de teste e promove para "Champion" se accuracy >= 85%.

# COMMAND ----------

# MAGIC %pip install torch==2.3.0 torchvision==0.18.0 timm==0.9.16 mlflow==2.13.0 Pillow==10.3.0 numpy==1.26.4 pandas==2.2.2 scikit-learn==1.4.2

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# COMMAND ----------

dbutils.widgets.text("catalog", "orange_disease_catalog", "Unity Catalog")
dbutils.widgets.text("schema", "orange_disease_schema", "Schema")
dbutils.widgets.text("model_name", "orange_disease_detector_model", "Model Name")
dbutils.widgets.text("min_accuracy", "0.85", "Min Accuracy to Promote")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
model_name = dbutils.widgets.get("model_name")
min_accuracy = float(dbutils.widgets.get("min_accuracy"))

DISEASE_LABELS = [
    "healthy", "citrus_canker", "greening_hlb",
    "brown_spot", "melanose", "phytophthora_gummosis",
]
NUM_CLASSES = len(DISEASE_LABELS)
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

print(f"Device: {DEVICE}")

# COMMAND ----------

# Get run_id from upstream task or find latest run
try:
    run_id = dbutils.jobs.taskValues.get(taskKey="model_training", key="run_id")
    print(f"Run ID from upstream task: {run_id}")
except Exception:
    mlflow.set_tracking_uri("databricks")
    experiment_name = f"/Users/{spark.sql('SELECT current_user()').collect()[0][0]}/orange-disease-detector"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment:
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="status = 'FINISHED'",
            order_by=["metrics.best_val_accuracy DESC"],
            max_results=1,
        )
        if len(runs) > 0:
            run_id = runs.iloc[0]["run_id"]
            print(f"Found latest run: {run_id}")
        else:
            raise RuntimeError("No finished MLflow runs found.")
    else:
        raise RuntimeError(f"MLflow experiment '{experiment_name}' not found.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Carregar modelo do MLflow

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
model_uri = f"runs:/{run_id}/model"
print(f"Loading model from: {model_uri}")
model = mlflow.pytorch.load_model(model_uri, map_location=DEVICE)
model.eval()
print("✅ Model loaded successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Carregar conjunto de teste

# COMMAND ----------

table_name = f"{catalog}.{schema}.image_metadata"
df_meta = spark.table(table_name).toPandas()
df_test = df_meta[df_meta["split"] == "test"].copy()
print(f"Test set: {len(df_test)} images")
print(df_test["label"].value_counts())


val_transform = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.143), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class TestDataset(Dataset):
    def __init__(self, df, transform=None):
        self.paths = df["file_path"].tolist()
        self.labels = df["label_idx"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=(128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


test_ds = TestDataset(df_test, transform=val_transform)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Avaliar no conjunto de teste

# COMMAND ----------

all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        preds = model(images).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

accuracy = float(accuracy_score(all_labels, all_preds))
f1_weighted = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
precision_per_class = precision_score(all_labels, all_preds, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
recall_per_class = recall_score(all_labels, all_preds, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
f1_per_class = f1_score(all_labels, all_preds, average=None, labels=list(range(NUM_CLASSES)), zero_division=0)
cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

print(f"\n{'='*60}")
print(f"Test Accuracy:    {accuracy:.4f} ({accuracy*100:.1f}%)")
print(f"Test F1 (weighted): {f1_weighted:.4f}")
print(f"\nPer-class metrics:")
for i, label in enumerate(DISEASE_LABELS):
    print(f"  {label:35s}  F1={f1_per_class[i]:.4f}  P={precision_per_class[i]:.4f}  R={recall_per_class[i]:.4f}")
print(f"{'='*60}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Matriz de Confusão

# COMMAND ----------

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=DISEASE_LABELS,
    yticklabels=DISEASE_LABELS,
    ax=ax,
)
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True", fontsize=12)
ax.set_title(f"Confusion Matrix — Test Set (Accuracy: {accuracy:.4f})", fontsize=14)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
cm_path = "/tmp/confusion_matrix.png"
plt.savefig(cm_path, dpi=100, bbox_inches="tight")
plt.close()
display(plt.imread(cm_path))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Imagens Mal-Classificadas

# COMMAND ----------

misclassified_idx = [i for i, (t, p) in enumerate(zip(all_labels, all_preds)) if t != p]
print(f"Misclassified: {len(misclassified_idx)} / {len(all_labels)} ({len(misclassified_idx)/len(all_labels)*100:.1f}%)")

if len(misclassified_idx) > 0:
    sample_wrong = misclassified_idx[:min(8, len(misclassified_idx))]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    for i, idx in enumerate(sample_wrong):
        img_tensor, true_label_idx = test_ds[idx]
        img_np = (img_tensor.permute(1, 2, 0).numpy() * std + mean).clip(0, 1)
        axes[i].imshow(img_np)
        axes[i].set_title(
            f"True: {DISEASE_LABELS[true_label_idx]}\nPred: {DISEASE_LABELS[all_preds[idx]]}",
            color="red", fontsize=8
        )
        axes[i].axis("off")
    for j in range(len(sample_wrong), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    wrong_path = "/tmp/misclassified.png"
    plt.savefig(wrong_path, dpi=100, bbox_inches="tight")
    plt.close()
    display(plt.imread(wrong_path))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Logar métricas e promover modelo

# COMMAND ----------

with mlflow.start_run(run_id=run_id):
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_f1_weighted", f1_weighted)
    mlflow.log_metric("test_num_samples", len(all_labels))
    mlflow.log_metric("test_misclassified", len(misclassified_idx))

    for i, label in enumerate(DISEASE_LABELS):
        mlflow.log_metric(f"test_f1_{label}", float(f1_per_class[i]))
        mlflow.log_metric(f"test_precision_{label}", float(precision_per_class[i]))
        mlflow.log_metric(f"test_recall_{label}", float(recall_per_class[i]))

    mlflow.log_artifact(cm_path, artifact_path="evaluation")
    if len(misclassified_idx) > 0:
        mlflow.log_artifact(wrong_path, artifact_path="evaluation")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({"labels": DISEASE_LABELS, "matrix": cm.tolist()}, f, indent=2)
        mlflow.log_artifact(f.name, artifact_path="evaluation")

print("✅ Metrics logged to MLflow.")

# COMMAND ----------

# Decide whether to register/promote model
full_model_name = f"{catalog}.{schema}.{model_name}"
promote_to_champion = accuracy >= min_accuracy

if promote_to_champion:
    print(f"\n✅ Accuracy {accuracy:.4f} >= threshold {min_accuracy}. Registering as Champion.")
    registered = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=full_model_name)
    print(f"   Model registered: {full_model_name} version {registered.version}")

    client = mlflow.tracking.MlflowClient()
    client.set_registered_model_alias(
        name=full_model_name,
        alias="Champion",
        version=registered.version,
    )
    print(f"   Alias 'Champion' set to version {registered.version}")
    dbutils.jobs.taskValues.set(key="model_version", value=str(registered.version))
    dbutils.jobs.taskValues.set(key="promoted", value=True)
else:
    print(f"\n⚠️  Accuracy {accuracy:.4f} < threshold {min_accuracy}. Model NOT promoted.")
    dbutils.jobs.taskValues.set(key="promoted", value=False)

print("\n" + "="*60)
print(f"Evaluation Summary")
print(f"  Test Accuracy: {accuracy:.4f}")
print(f"  Min Required:  {min_accuracy:.4f}")
print(f"  Promoted:      {promote_to_champion}")
print("="*60)
