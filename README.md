# Orange Disease Detector — Detector de Doenças em Laranja com Databricks

## Visão Geral

Sistema de detecção automática de doenças em laranjas/citros a partir de imagens, utilizando redes neurais convolucionais profundas (EfficientNet-B3) treinadas com PyTorch. O pipeline de MLOps é totalmente integrado ao **Databricks** com rastreamento de experimentos via **MLflow** e deploy automático em **Model Serving**.

A API REST permite receber imagens via upload multipart ou base64 e retorna a classificação da doença com nível de confiança e recomendações de tratamento.

---

## Arquitetura

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CLIENTE (HTTP)                               │
│          curl / Python / JavaScript / Mobile                        │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ POST /detect  (multipart ou base64)
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      FastAPI REST API                               │
│   src/api/app.py  ·  src/api/routes.py  ·  src/api/schemas.py      │
│                                                                     │
│   ┌──────────────────────────────────────────────────────────┐     │
│   │  ImagePreprocessor  →  DiseasePredictor  →  Response     │     │
│   └──────────────────────────────────────────────────────────┘     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ MLflow model load / serving endpoint call
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       DATABRICKS WORKSPACE                          │
│                                                                     │
│  ┌──────────────┐   ┌──────────────┐   ┌─────────────────────┐    │
│  │ Unity Catalog│   │    MLflow    │   │  Model Serving      │    │
│  │   (Delta)    │   │  Tracking    │   │  Endpoint           │    │
│  └──────────────┘   └──────────────┘   └─────────────────────┘    │
│                                                                     │
│  Pipeline (Databricks Asset Bundles / DAB):                         │
│  01_data_preparation → 02_model_training                           │
│  → 03_model_evaluation → 04_model_deployment                       │
└─────────────────────────────────────────────────────────────────────┘
```

**Componentes principais:**

| Componente | Descrição |
|---|---|
| `src/api/` | FastAPI REST API com endpoints de detecção |
| `src/model/` | Treinamento, predição e avaliação com PyTorch + EfficientNet-B3 |
| `src/data/` | Carregamento e pré-processamento de imagens |
| `src/deploy/` | Deploy no Databricks Model Serving via SDK |
| `notebooks/` | Notebooks Databricks para pipeline MLOps completo |

---

## Pré-requisitos

- **Python** 3.10+
- **Databricks workspace** (Azure, AWS ou GCP)
- **Databricks CLI** (v0.200+)
- Acesso ao **Unity Catalog**
- Dataset de imagens de doenças de laranja (ver [Dataset Recomendado](#dataset-recomendado))
- *(Opcional)* GPU local para treinamento acelerado

---

## Configuração do Ambiente Local

### 1. Clonar e instalar dependências

```bash
# Clonar o repositório
git clone https://github.com/invillia/orange-disease-detector.git
cd orange-disease-detector

# Criar ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

# Instalar dependências
pip install -r requirements.txt

# Ou instalar em modo desenvolvimento
pip install -e ".[dev]"
```

### 2. Configurar variáveis de ambiente

```bash
cp .env.example .env
# Edite o arquivo .env com suas credenciais Databricks
```

Variáveis obrigatórias no `.env`:

```env
DATABRICKS_HOST=https://seu-workspace.azuredatabricks.net
DATABRICKS_TOKEN=seu-personal-access-token
MLFLOW_TRACKING_URI=databricks
MLFLOW_EXPERIMENT_NAME=/Users/seu-email/orange-disease-detector
```

### 3. Instalar e configurar o Databricks CLI

```bash
pip install databricks-cli

# Configurar autenticação
databricks configure --token
# Informe: Host e Token quando solicitado

# Verificar conexão
databricks workspace list /
```

---

## Configuração do Databricks

### 1. Preparar o Dataset

Baixe o dataset do Kaggle (ver [Dataset Recomendado](#dataset-recomendado)) e faça upload para o DBFS:

```bash
# Upload via CLI
databricks fs mkdirs dbfs:/FileStore/citrus_disease_dataset

# Upload de cada classe
for class in healthy citrus_canker greening_hlb brown_spot melanose phytophthora_gummosis; do
    databricks fs cp -r ./dataset/$class dbfs:/FileStore/citrus_disease_dataset/$class
done

# Verificar
databricks fs ls dbfs:/FileStore/citrus_disease_dataset/
```

O dataset deve estar organizado assim no DBFS:
```
/dbfs/FileStore/citrus_disease_dataset/
├── healthy/
│   ├── img001.jpg
│   └── ...
├── citrus_canker/
├── greening_hlb/
├── brown_spot/
├── melanose/
└── phytophthora_gummosis/
```

### 2. Configurar Cluster para Treinamento

No Databricks, crie um cluster com as seguintes configurações:

| Parâmetro | Valor recomendado |
|---|---|
| **Runtime** | 14.3 LTS ML (GPU) |
| **Node type** | Standard_NC6s_v3 (Azure) / p3.xlarge (AWS) |
| **Workers** | 1 (GPU) |
| **Libraries** | Instaladas via notebook `%pip install` |

### 3. Configurar Unity Catalog e MLflow

```sql
-- Execute no SQL Editor do Databricks
CREATE CATALOG IF NOT EXISTS orange_disease_catalog;
CREATE SCHEMA IF NOT EXISTS orange_disease_catalog.orange_disease_schema;
```

No MLflow, o experimento é criado automaticamente pelo notebook `01_data_preparation.py`.

### 4. Deploy com Databricks Asset Bundles (DAB)

```bash
# Validar configuração
databricks bundle validate

# Deploy no ambiente de desenvolvimento
databricks bundle deploy --target dev

# Executar o pipeline de treinamento completo
databricks bundle run orange_disease_training_job --target dev

# Deploy em produção
databricks bundle deploy --target prod
databricks bundle run orange_disease_training_job --target prod
```

---

## Executar Localmente

```bash
# Iniciar a API (certifique-se de ter o .env configurado)
python main.py
```

A API estará disponível em `http://localhost:8001`.

- **Swagger UI**: http://localhost:8001/docs
- **ReDoc**: http://localhost:8001/redoc
- **Health check**: http://localhost:8001/health

---

## Uso da API

### Detectar doença via upload de imagem

```bash
curl -X POST http://localhost:8001/detect \
  -F "file=@orange_image.jpg"
```

Resposta esperada:
```json
{
  "filename": "orange_image.jpg",
  "disease": "citrus_canker",
  "confidence": 0.923,
  "all_scores": {
    "healthy": 0.021,
    "citrus_canker": 0.923,
    "greening_hlb": 0.018,
    "brown_spot": 0.012,
    "melanose": 0.014,
    "phytophthora_gummosis": 0.012
  },
  "is_healthy": false,
  "processing_time_ms": 45.3,
  "recommendations": [
    "Isolar imediatamente a área afetada — doença de notificação obrigatória.",
    "Eliminar e incinerar todo material infectado.",
    "Aplicar bactericidas à base de cobre (oxicloreto de cobre) preventivamente.",
    "Não transitar entre áreas com e sem doença sem desinfecção."
  ]
}
```

### Detectar doença via base64

```bash
# Converter imagem para base64
IMG_B64=$(base64 -w 0 orange_image.jpg)

curl -X POST http://localhost:8001/detect/base64 \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\": \"$IMG_B64\"}"
```

### Listar doenças detectáveis

```bash
curl http://localhost:8001/diseases
```

### Informações do modelo

```bash
curl http://localhost:8001/model/info
```

### Exemplo em Python

```python
import base64
import requests

# Via upload
with open("orange.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8001/detect",
        files={"file": ("orange.jpg", f, "image/jpeg")},
    )
print(response.json())

# Via base64
with open("orange.jpg", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

response = requests.post(
    "http://localhost:8001/detect/base64",
    json={"image_base64": img_b64},
)
print(response.json())
```

---

## Executar Testes

```bash
# Todos os testes
pytest tests/ -v

# Com cobertura de código
pytest tests/ -v --cov=src --cov-report=term-missing

# Apenas testes da API
pytest tests/test_api.py -v

# Apenas testes do preprocessador
pytest tests/test_preprocessor.py -v

# Apenas testes do modelo
pytest tests/test_model.py -v
```

---

## Estrutura do Projeto

```
orange-disease-detector/
├── main.py                          # Ponto de entrada da API (uvicorn)
├── databricks.yml                   # Databricks Asset Bundle (DAB) config
├── pyproject.toml                   # Configuração do pacote Python
├── requirements.txt                 # Dependências com versões pinadas
├── .env.example                     # Template de variáveis de ambiente
├── README.md                        # Esta documentação
│
├── src/                             # Código-fonte principal
│   ├── config/
│   │   └── settings.py             # Configurações via Pydantic Settings
│   ├── api/
│   │   ├── app.py                  # Aplicação FastAPI (lifespan, middleware, CORS)
│   │   ├── routes.py               # Endpoints /detect, /diseases, /model/info
│   │   └── schemas.py              # Modelos Pydantic de request/response
│   ├── data/
│   │   ├── loader.py               # ImageDataLoader com splits e WeightedSampler
│   │   └── preprocessor.py         # ImagePreprocessor (augmentation + normalize)
│   ├── model/
│   │   ├── trainer.py              # DiseaseDetectorTrainer (PyTorch + MLflow)
│   │   ├── predictor.py            # DiseasePredictor (singleton, load from MLflow)
│   │   └── evaluator.py            # ModelEvaluator (métricas + confusion matrix)
│   └── deploy/
│       └── deployer.py             # DatabricksDeployer (register + endpoint)
│
├── notebooks/                       # Notebooks Databricks
│   ├── 01_data_preparation.py      # Ingestão e organização do dataset
│   ├── 02_model_training.py        # Fine-tuning do EfficientNet-B3
│   ├── 03_model_evaluation.py      # Avaliação e promoção do modelo
│   └── 04_model_deployment.py      # Deploy no Model Serving
│
└── tests/                           # Testes automatizados (pytest)
    ├── test_api.py                  # Testes dos endpoints FastAPI
    ├── test_model.py               # Testes do preditor de doenças
    └── test_preprocessor.py        # Testes do pré-processamento de imagens
```

---

## Doenças Detectáveis

| Classe | Nome (PT) | Descrição | Sintomas Principais | Severidade |
|--------|-----------|-----------|---------------------|------------|
| `healthy` | Saudável | Fruto sem sinais de doença | Cor uniforme, casca lisa | — |
| `citrus_canker` | Cancro Cítrico | Doença bacteriana (*Xanthomonas citri*) | Lesões circulares com halo amarelo, casca áspera | 🔴 Alta |
| `greening_hlb` | Greening (HLB) | Doença causada por *Candidatus Liberibacter*, transmitida pelo psilídeo | Amarelecimento assimétrico, frutos deformados, sementes abortadas | 🔴 Crítica |
| `brown_spot` | Mancha Marrom | Doença fúngica por *Alternaria alternata* | Manchas marrons com halo amarelo, necroses em folhas jovens | 🟡 Média |
| `melanose` | Melanose | Fungo *Diaporthe citri* em madeira morta | Pontuações escuras e rugosas na casca | 🟢 Baixa |
| `phytophthora_gummosis` | Gomose de Phytophthora | *Phytophthora parasitica/citrophthora* no colo | Exsudação de goma no tronco, lesões encharcadas, declínio da planta | 🔴 Alta |

---

## Pipeline de Treinamento

| Notebook | Função |
|----------|--------|
| `01_data_preparation.py` | Verifica o dataset, gera splits train/val/test (70/15/15), salva metadados em Delta Table no Unity Catalog e registra estatísticas no MLflow |
| `02_model_training.py` | Fine-tunes EfficientNet-B3 com data augmentation, WeightedSampler e CrossEntropyLoss com pesos de classe. Loga métricas e o modelo no MLflow. Suporta early stopping |
| `03_model_evaluation.py` | Carrega o melhor modelo do MLflow, avalia no conjunto de teste, gera confusion matrix, exibe imagens mal-classificadas e promove para alias `Champion` se accuracy ≥ 85% |
| `04_model_deployment.py` | Carrega o modelo Champion do Unity Catalog, cria ou atualiza o endpoint de Model Serving, aguarda o endpoint ficar READY e exibe exemplos de uso |

---

## Dataset Recomendado

### Opção 1: Kaggle Citrus Disease Dataset
- **URL**: https://www.kaggle.com/datasets/dtrilsbeek/citrus-leaves-prepared
- Contém imagens de folhas e frutos de citros com múltiplas doenças
- Formato: imagens JPEG organizadas por classe

### Opção 2: PlantVillage Dataset
- **URL**: https://www.kaggle.com/datasets/emmarex/plantdisease
- Dataset amplo de doenças em plantas (inclui citros)

### Fazer download e upload para o Databricks

```bash
# Instalar Kaggle CLI
pip install kaggle

# Configurar API key (~/.kaggle/kaggle.json)
kaggle datasets download -d dtrilsbeek/citrus-leaves-prepared
unzip citrus-leaves-prepared.zip -d ./dataset

# Reorganizar para as classes do projeto
# Renomear diretórios conforme os labels do modelo se necessário

# Upload para DBFS
databricks fs cp -r ./dataset dbfs:/FileStore/citrus_disease_dataset --overwrite
```

---

## Desenvolvimento

### Qualidade de código

```bash
# Linting com ruff
ruff check src/ tests/

# Type checking com mypy
mypy src/

# Formatação
ruff format src/ tests/
```

### Variáveis de ambiente para desenvolvimento local

Para testar sem Databricks, defina:
```env
MLFLOW_TRACKING_URI=./mlruns   # MLflow local
DATABRICKS_HOST=               # Deixe vazio
DATABRICKS_TOKEN=              # Deixe vazio
```

O predictor tentará carregar o modelo do MLflow registry e, caso falhe, criará um modelo base não-treinado para fins de desenvolvimento.

---

## Licença

MIT License — consulte o arquivo [LICENSE](LICENSE) para detalhes.
