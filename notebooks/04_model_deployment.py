# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Deploy do Modelo
# MAGIC Cria ou atualiza o endpoint de Model Serving no Databricks com o modelo Champion.

# COMMAND ----------

# MAGIC %pip install mlflow==2.13.0 databricks-sdk==0.27.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import base64
import io
import json
import time

import mlflow
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedModelInput,
    ServedModelInputWorkloadSize,
)

# COMMAND ----------

dbutils.widgets.text("model_name", "orange_disease_detector_model", "Model Name")
dbutils.widgets.text("serving_endpoint_name", "orange-disease-detector-endpoint", "Endpoint Name")
dbutils.widgets.text("catalog", "orange_disease_catalog", "Unity Catalog")
dbutils.widgets.text("schema", "orange_disease_schema", "Schema")
dbutils.widgets.text("workload_size", "Small", "Workload Size (Small/Medium/Large)")
dbutils.widgets.text("scale_to_zero", "true", "Scale to Zero (true/false)")

model_name = dbutils.widgets.get("model_name")
serving_endpoint_name = dbutils.widgets.get("serving_endpoint_name")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
workload_size = dbutils.widgets.get("workload_size")
scale_to_zero = dbutils.widgets.get("scale_to_zero").lower() == "true"

full_model_name = f"{catalog}.{schema}.{model_name}"
print(f"Model: {full_model_name}")
print(f"Endpoint: {serving_endpoint_name}")
print(f"Workload size: {workload_size} | Scale to zero: {scale_to_zero}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verificar modelo Champion no Unity Catalog

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
client = mlflow.tracking.MlflowClient()

try:
    champion_version = client.get_model_version_by_alias(name=full_model_name, alias="Champion")
    model_version = champion_version.version
    print(f"✅ Champion model found: {full_model_name} version {model_version}")
    print(f"   Status: {champion_version.status}")
    print(f"   Created: {champion_version.creation_timestamp}")
except Exception:
    # Fall back to latest version
    versions = client.get_latest_versions(full_model_name)
    if not versions:
        raise RuntimeError(f"No versions found for model '{full_model_name}'")
    model_version = versions[-1].version
    print(f"⚠️  No Champion alias found. Using latest version: {model_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Criar ou Atualizar Endpoint de Serving

# COMMAND ----------

w = WorkspaceClient()

size_map = {
    "small": ServedModelInputWorkloadSize.SMALL,
    "medium": ServedModelInputWorkloadSize.MEDIUM,
    "large": ServedModelInputWorkloadSize.LARGE,
}
workload_enum = size_map.get(workload_size.lower(), ServedModelInputWorkloadSize.SMALL)

served_model = ServedModelInput(
    model_name=full_model_name,
    model_version=model_version,
    workload_size=workload_enum,
    scale_to_zero_enabled=scale_to_zero,
)

# Check if endpoint already exists
try:
    existing_endpoint = w.serving_endpoints.get(name=serving_endpoint_name)
    print(f"Endpoint '{serving_endpoint_name}' exists. Updating to version {model_version}…")
    w.serving_endpoints.update_config(
        name=serving_endpoint_name,
        served_models=[served_model],
    )
    print("✅ Endpoint update request submitted.")
except Exception:
    print(f"Creating new endpoint '{serving_endpoint_name}'…")
    w.serving_endpoints.create(
        name=serving_endpoint_name,
        config=EndpointCoreConfigInput(served_models=[served_model]),
    )
    print("✅ Endpoint creation request submitted.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Aguardar endpoint ficar pronto

# COMMAND ----------

TIMEOUT_S = 600
POLL_S = 15
deadline = time.time() + TIMEOUT_S
print(f"Waiting up to {TIMEOUT_S}s for endpoint to be READY…")

while time.time() < deadline:
    endpoint = w.serving_endpoints.get(name=serving_endpoint_name)
    state = endpoint.state
    ready = str(getattr(state, "ready", ""))
    config_update = str(getattr(state, "config_update", ""))
    print(f"  State: ready={ready}, config_update={config_update}")
    if ready == "READY":
        print("✅ Endpoint is READY!")
        break
    time.sleep(POLL_S)
else:
    raise TimeoutError(f"Endpoint '{serving_endpoint_name}' did not become READY within {TIMEOUT_S}s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Testar o Endpoint

# COMMAND ----------

from PIL import Image
import numpy as np

# Create a synthetic test image (orange-colored)
test_img = Image.new("RGB", (224, 224), color=(255, 165, 0))
buf = io.BytesIO()
test_img.save(buf, format="JPEG")
img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

endpoint_url = f"{w.config.host}/serving-endpoints/{serving_endpoint_name}/invocations"
token = w.config.token

print(f"Testing endpoint: {endpoint_url}")

response = requests.post(
    endpoint_url,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json={"inputs": [{"image_base64": img_b64}]},
    timeout=60,
)

print(f"Status code: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print("✅ Endpoint test successful!")
    print(json.dumps(result, indent=2))
else:
    print(f"⚠️  Endpoint test failed: {response.text}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resumo do Deploy

# COMMAND ----------

workspace_host = w.config.host
endpoint_url = f"{workspace_host}/serving-endpoints/{serving_endpoint_name}/invocations"

print("=" * 70)
print("✅ Deployment Complete!")
print(f"   Model:    {full_model_name} v{model_version}")
print(f"   Endpoint: {serving_endpoint_name}")
print(f"   URL:      {endpoint_url}")
print("=" * 70)

print("\n--- Example: Python ---")
print(f"""
import base64, requests
from PIL import Image
import io

img = Image.open("orange.jpg")
buf = io.BytesIO()
img.save(buf, format="JPEG")
img_b64 = base64.b64encode(buf.getvalue()).decode()

response = requests.post(
    "{endpoint_url}",
    headers={{"Authorization": "Bearer <YOUR_TOKEN>", "Content-Type": "application/json"}},
    json={{"inputs": [{{"image_base64": img_b64}}]}},
)
print(response.json())
""")

print("--- Example: curl ---")
print(f"""
IMG_B64=$(base64 -w 0 orange.jpg)
curl -X POST "{endpoint_url}" \\
  -H "Authorization: Bearer $DATABRICKS_TOKEN" \\
  -H "Content-Type: application/json" \\
  -d '{{"inputs": [{{"image_base64": "'$IMG_B64'"}}]}}'
""")

# COMMAND ----------

dbutils.jobs.taskValues.set(key="endpoint_url", value=endpoint_url)
dbutils.jobs.taskValues.set(key="endpoint_name", value=serving_endpoint_name)
