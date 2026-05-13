# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Treinamento do Modelo
# MAGIC Fine-tuning do EfficientNet-B3 para detecção de doenças em laranja.

# COMMAND ----------

# MAGIC %pip install torch==2.3.0 torchvision==0.18.0 timm==0.9.16 mlflow==2.13.0 Pillow==10.3.0 numpy==1.26.4 pandas==2.2.2 scikit-learn==1.4.2

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import time
import logging
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from PIL import Image
from sklearn.metrics import f1_score
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# COMMAND ----------

# Widget parameters
dbutils.widgets.text("catalog", "orange_disease_catalog", "Unity Catalog")
dbutils.widgets.text("schema", "orange_disease_schema", "Schema")
dbutils.widgets.text("model_name", "orange_disease_detector_model", "Model Name")
dbutils.widgets.text("base_model", "efficientnet_b3", "Base Model (timm)")
dbutils.widgets.text("num_epochs", "30", "Number of Epochs")
dbutils.widgets.text("batch_size", "32", "Batch Size")
dbutils.widgets.text("learning_rate", "0.0001", "Learning Rate")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
model_name = dbutils.widgets.get("model_name")
base_model_name = dbutils.widgets.get("base_model")
num_epochs = int(dbutils.widgets.get("num_epochs"))
batch_size = int(dbutils.widgets.get("batch_size"))
learning_rate = float(dbutils.widgets.get("learning_rate"))

DISEASE_LABELS = [
    "healthy", "citrus_canker", "greening_hlb",
    "brown_spot", "melanose", "phytophthora_gummosis",
]
NUM_CLASSES = len(DISEASE_LABELS)
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Carregar metadados do Delta Table

# COMMAND ----------

table_name = f"{catalog}.{schema}.image_metadata"
try:
    df_meta = spark.table(table_name).toPandas()
    print(f"✅ Metadata loaded: {len(df_meta)} images")
    display(df_meta.groupby(["label", "split"]).size().reset_index(name="count"))
except Exception as e:
    raise RuntimeError(f"Could not load metadata table '{table_name}': {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Definir Dataset e Transforms

# COMMAND ----------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.143), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class CitrusDataset(Dataset):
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


def make_weighted_sampler(labels):
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
    counts = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    sample_weights = [weights[l] for l in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


df_train = df_meta[df_meta["split"] == "train"]
df_val = df_meta[df_meta["split"] == "val"]

train_ds = CitrusDataset(df_train, transform=train_transform)
val_ds = CitrusDataset(df_val, transform=val_transform)

sampler = make_weighted_sampler(df_train["label_idx"].tolist())
train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train: {len(train_ds)} images | Val: {len(val_ds)} images")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Construir e treinar o modelo

# COMMAND ----------

# Class weights for loss function
counts = np.bincount(df_train["label_idx"].tolist(), minlength=NUM_CLASSES).astype(float)
counts = np.where(counts == 0, 1, counts)
class_weights = torch.tensor(1.0 / counts / (1.0 / counts).sum(), dtype=torch.float32).to(DEVICE)

# Build model
model = timm.create_model(base_model_name, pretrained=True, num_classes=NUM_CLASSES)
model = model.to(DEVICE)
print(f"Model: {base_model_name} | Params: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Loop de Treinamento com MLflow

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
experiment_name = f"/Users/{spark.sql('SELECT current_user()').collect()[0][0]}/orange-disease-detector"
mlflow.set_experiment(experiment_name)


def run_epoch(loader, training=True):
    model.train(training)
    total_loss = 0.0
    all_preds, all_labels = [], []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    n = len(all_labels)
    avg_loss = total_loss / n if n > 0 else 0.0
    accuracy = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
    return {"loss": avg_loss, "accuracy": accuracy, "f1": f1}


best_val_acc = 0.0
best_run_id = None
no_improve = 0
PATIENCE = 7

with mlflow.start_run(run_name=f"training_{base_model_name}") as run:
    mlflow.log_params({
        "base_model": base_model_name,
        "num_classes": NUM_CLASSES,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": 1e-4,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "disease_labels": ",".join(DISEASE_LABELS),
    })

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_m = run_epoch(train_loader, training=True)
        val_m = run_epoch(val_loader, training=False)
        elapsed = time.time() - t0

        mlflow.log_metrics({
            "train_loss": train_m["loss"],
            "train_accuracy": train_m["accuracy"],
            "train_f1": train_m["f1"],
            "val_loss": val_m["loss"],
            "val_accuracy": val_m["accuracy"],
            "val_f1": val_m["f1"],
        }, step=epoch)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"train_loss={train_m['loss']:.4f} acc={train_m['accuracy']:.4f} | "
            f"val_loss={val_m['loss']:.4f} acc={val_m['accuracy']:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            no_improve = 0
            torch.save(model.state_dict(), "/tmp/best_model.pt")
            print(f"  ✅ New best model saved (val_acc={best_val_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"  ⏹ Early stopping at epoch {epoch}")
                break

        scheduler.step()

    # Reload best weights and log to MLflow
    model.load_state_dict(torch.load("/tmp/best_model.pt", map_location=DEVICE))
    model.eval()
    mlflow.pytorch.log_model(model, artifact_path="model")
    mlflow.log_metric("best_val_accuracy", best_val_acc)
    best_run_id = run.info.run_id
    print(f"\n✅ Model logged. Run ID: {best_run_id}")
    print(f"   Best val accuracy: {best_val_acc:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Salvar Run ID para próximo notebook

# COMMAND ----------

dbutils.jobs.taskValues.set(key="run_id", value=best_run_id)
dbutils.jobs.taskValues.set(key="best_val_accuracy", value=best_val_acc)
print(f"Run ID saved for downstream tasks: {best_run_id}")
print(f"Best val accuracy: {best_val_acc:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Visualizar predições de amostra

# COMMAND ----------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

model.eval()
df_val_sample = df_val.sample(min(8, len(df_val)), random_state=42)
sample_ds = CitrusDataset(df_val_sample, transform=val_transform)
sample_loader = DataLoader(sample_ds, batch_size=8, shuffle=False)

images_batch, labels_batch = next(iter(sample_loader))
with torch.no_grad():
    preds = model(images_batch.to(DEVICE)).argmax(1).cpu().numpy()

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
mean = np.array(IMAGENET_MEAN)
std = np.array(IMAGENET_STD)

for i, ax in enumerate(axes):
    if i >= len(images_batch):
        ax.axis("off")
        continue
    img_np = images_batch[i].permute(1, 2, 0).numpy()
    img_np = (img_np * std + mean).clip(0, 1)
    ax.imshow(img_np)
    true_label = DISEASE_LABELS[labels_batch[i].item()]
    pred_label = DISEASE_LABELS[preds[i]]
    color = "green" if true_label == pred_label else "red"
    ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=8)
    ax.axis("off")

plt.tight_layout()
plt.savefig("/tmp/sample_predictions.png", dpi=100, bbox_inches="tight")
plt.close()

with mlflow.start_run(run_id=best_run_id):
    mlflow.log_artifact("/tmp/sample_predictions.png", artifact_path="predictions")

display(plt.imread("/tmp/sample_predictions.png"))
print("✅ Sample predictions logged to MLflow.")
