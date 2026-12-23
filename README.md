# 📊 PulseAI — Customer Feedback Intelligence Engine

PulseAI is an end-to-end customer feedback analysis platform built with FastAPI, Streamlit, SQLite, Scikit-learn, PyTorch, Hugging Face Transformers, Sentence Transformers, and BERTopic. It transforms unstructured customer reviews and complaints into sentiment insights, recurring topics, semantic clusters, emerging issue alerts, and prioritized concerns — running locally on CPU without paid APIs.

---

## 📌 Problem Statement

Organizations collect large volumes of unstructured feedback across product reviews, surveys, and support channels. Reviewing these records manually is slow, inconsistent, and makes it difficult to spot recurring product problems or sudden complaint spikes before they escalate.

---

## 🎯 Objectives

- Automatically classify customer feedback into **Positive**, **Neutral**, and **Negative** sentiment.
- Compare classical Machine Learning baselines against a pretrained 3-class transformer model.
- Discover recurring customer topics and semantic clusters without predefined categories.
- Detect emerging complaint spikes statistically using historical time-window comparisons.
- Prioritize urgent issues (**Critical / High / Medium / Low**) with transparent explanations.
- Deliver an interactive dashboard connected to a modular REST API and local SQLite database.

---

## ✨ Key Features

### 📊 Overview
- High-level KPI metrics for total feedback, discovered topics, high/critical issues, and emerging alerts.
- Interactive sentiment distribution chart and weekly feedback volume trends.
- Recent feedback feed with sentiment and priority summaries.

### 💬 Feedback Analysis
- Individual feedback entry with immediate sentiment, confidence, and priority scoring.
- Bulk CSV upload with schema validation, duplicate flagging, and a downloadable CSV template.
- Searchable, filterable feedback table with CSV/JSON feedback and summary exports.

### 🔗 Topic & Semantic Intelligence
- Automated topic discovery using BERTopic (or TF-IDF + NMF) with keywords, representative quotes, and CSV/JSON export.
- Unsupervised semantic clustering (K-Means and HDBSCAN) with PCA/UMAP 2D projection, silhouette score, and near-duplicate detection.
- Rule-based aspect-based sentiment analysis across 7 business aspects with contrast-clause and negation handling.
- Cosine-similarity search over cached sentence embeddings to retrieve related customer feedback.

### 📈 Trends & Priorities
- Daily, weekly, and monthly feedback volume, Net Sentiment Index, and product/category comparisons with flexible filters.
- Algorithmic emerging issue detection using rolling baselines, z-scores, percentage change, and supporting evidence with CSV/JSON export.
- Priority queue combining an explainable rule-based baseline and a selectable supervised Logistic Regression model.

### 📉 Model Evaluation
- Held-out duplicate-aware comparison of TF-IDF classical ML classifiers and a pretrained 3-class RoBERTa transformer.
- Priority prediction comparison between the rule-based baseline and supervised TF-IDF Logistic Regression.
- Accuracy, precision, recall, F1-score, CPU latency, confusion matrices, clustering silhouette score, and CSV/JSON report downloads.

---

## 🧩 System Architecture

```text
+-------------------------------------------------------------------+
|                   Streamlit Frontend (frontend/)                  |
|  Overview | Feedback | Topics & Semantics | Trends | Evaluation   |
+---------------------------------+---------------------------------+
                                  |
                             REST APIs
                                  |
+---------------------------------v---------------------------------+
|                    FastAPI Backend (backend/)                     |
|     Routes  |  Pydantic Schemas  |  Model Manager  |  Pipeline    |
+---------------------------------+---------------------------------+
                                  |
            +---------------------+---------------------+
            |                                           |
+-----------v-----------+                   +-----------v-----------+
|   ML / NLP Engine     |                   |   SQLite Database     |
|  Preprocessing        |                   |  Feedback Records     |
|  Sentiment (ML/RoB.)  |                   |  Analysis Snapshots   |
|  MiniLM Embeddings    |                   |  Evaluation Reports   |
|  BERTopic / NMF       |                   +-----------------------+
|  Clustering & ABSA    |
|  Trends & Alerts      |
|  Priority Prediction  |
+-----------------------+
```

---

## 🛠️ Technology Stack

- **Frontend:** Streamlit, Plotly, Requests
- **Backend:** FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, Python-multipart
- **Machine Learning:** Scikit-learn, Pandas, NumPy, SciPy, Joblib, UMAP
- **NLP:** PyTorch (CPU), Hugging Face Transformers, Sentence Transformers, BERTopic, NLTK
- **Database:** SQLite (WAL mode)
- **Development Tools:** Python (3.11 – 3.13), Pytest, HTTPX, PowerShell, Git

---

## 📂 Project Structure

```text
PulseAI/
├── Snapshots/                  # Application screenshots
├── backend/
│   ├── main.py                 # FastAPI entry point
│   ├── config.py               # Environment & path configuration
│   ├── database.py             # SQLite persistence layer
│   ├── routes/                 # REST API endpoints
│   ├── schemas/                # Pydantic validation schemas
│   ├── services/               # Lazy model cache & pipeline orchestrator
│   ├── ml/                     # Preprocessing, NLP, ML, analytics & evaluation
│   ├── data/                   # Synthetic demo dataset & CSV template
│   ├── models/                 # Trained .joblib files (gitignored)
│   ├── scripts/                # Model download, training & evaluation CLIs
│   ├── reports/                # Generated evaluation outputs (gitignored)
│   ├── tests/                  # Automated unit & integration tests
│   ├── pytest.ini
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── app.py                  # Entry point & 5-page navigation
│   ├── views/                  # Overview, Feedback, Topics, Trends, Evaluation
│   ├── components/             # Plotly charts, sidebar & minimal theme styles
│   ├── services/api_client.py  # REST API client
│   ├── utils/helpers.py        # UI formatting helpers
│   ├── assets/                 # Static frontend assets
│   ├── .streamlit/config.toml  # Streamlit theme & minimal toolbar config
│   ├── requirements.txt
│   └── .env.example
├── .gitignore
├── README.md
├── setup.ps1                   # Windows dependency installer
└── run.ps1                     # Windows launcher for both services
```

---

## 🚀 How to Run

### 1. Clone the Repository

```powershell
git clone https://github.com/Shubham230305/PulseAI--Customer-Feedback-Intelligence-Engine.git
cd PulseAI--Customer-Feedback-Intelligence-Engine
```

### 2. Install Dependencies & Pre-Download Models

```powershell
# Creates separate backend\.venv and frontend\.venv and downloads pretrained models
.\setup.ps1 -DownloadModels

# Optional: install into a single shared root .venv instead
# .\setup.ps1 -SharedVenv -DownloadModels
```

### 3. Launch Both Applications

```powershell
.\run.ps1
```

- **Streamlit Dashboard:** `http://127.0.0.1:8501`
- **FastAPI Backend & Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Independently (Optional)

```powershell
# Backend
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend
streamlit run app.py --server.port 8501
```

### 5. Scripts & Tests (from `backend/`)

```powershell
python scripts\train_models.py
python scripts\evaluate_models.py --include-transformer
pytest -v
```

---

## 📸 Interface Snapshots

### 📊 Overview Dashboard
![Overview](Snapshots/Overview.png)

### 💬 Feedback Analysis
![Feedback Analysis](Snapshots/Feedback_Analysis.png)

### 🔗 Topic & Semantic Intelligence
![Topic Intelligence](Snapshots/Topic_Semantic_Intelligence.png)

### 📈 Trends & Priorities
![Trends and Priorities](Snapshots/Trends_Priorities.png)

### 📉 Model Evaluation
![Model Evaluation](Snapshots/Model_Evaluation.png)

---

## 🔄 Main Modules

- **Data Validation & Preprocessing:** Cleans HTML/URLs/whitespace, preserves negation, detects duplicates, and normalizes dates and ratings without fabricating missing values.
- **Sentiment Classification:** Combines TF-IDF classical classifiers (Logistic Regression, Multinomial Naive Bayes, calibrated Linear SVM) with a genuine 3-class pretrained RoBERTa model.
- **Semantic Embeddings:** Generates and caches `all-MiniLM-L6-v2` embeddings for similarity search, near-duplicate detection, clustering, and topic modeling.
- **Topic Modeling & Clustering:** Runs BERTopic (or TF-IDF + NMF) for topic discovery and K-Means / HDBSCAN for unsupervised clustering with silhouette scoring.
- **Aspect-Based Sentiment Analysis:** Applies rule-based keyword extraction with contrast-clause splitting and negation-aware polarity across 7 product/service aspects.
- **Trend Analysis & Emerging Issue Detection:** Computes time-series trends and identifies sudden spikes or newly emerging complaints using rolling baselines, z-scores, and percentage change.
- **Priority Prediction:** Ranks feedback into Critical, High, Medium, and Low tiers using an explainable rule-based baseline or a supervised Logistic Regression classifier.
- **REST API & Persistence:** Exposes validated FastAPI endpoints with lazy model caching and stores feedback, analysis snapshots, and evaluation reports in SQLite.

---

## 📊 Dataset & Model Evaluation

- **Demonstration Dataset:** `backend/data/sample_feedback.csv` contains **231 synthetically generated records** spanning 120 days (generated by `backend/data/generate_sample_data.py` with `is_synthetic=True`). It includes 5 products, 6 categories, exact duplicates, and a simulated checkout/payment outage spike. It is **not** real customer data.
- **Model Credits:**
  - Sentiment Transformer: [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (3-class: negative, neutral, positive).
  - Semantic Embeddings: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
  - Third-party pretrained models and libraries remain subject to their respective upstream licenses and terms of use.
- **Evaluation Methodology:** Duplicate-aware `StratifiedGroupKFold` split (`seed=42`, 184 train / 47 test) with TF-IDF vectorizers fit strictly on training folds.
- **Sentiment Results (Synthetic Labels, CPU):**
  - TF-IDF + Logistic Regression / Multinomial NB / Linear SVM: `0.532` accuracy, `0.314` macro F1 (`< 0.16 ms/item`)
  - Zero-shot RoBERTa: `0.702` accuracy, `0.529` macro F1, `0.652` weighted F1 (`~14.5 ms/item`)
- **Priority Results (Synthetic Labels, CPU):**
  - Rule-Based Baseline: `0.681` accuracy, `0.591` macro F1 (`0.236 ms/item`)
  - Supervised TF-IDF + Logistic Regression: `0.553` accuracy, `0.490` macro F1 (`0.080 ms/item`)
- **Limitations:** Because evaluation runs on synthetic labels from a compact templated dataset, these metrics do **not** represent real-world production accuracy. Rule-based aspect extraction may miss implicit aspects, and SQLite targets local single-user workloads.

---

## 🔮 Future Scope

- Evaluate and fine-tune sentiment and priority models on genuine labeled customer support datasets.
- Replace rule-based aspect extraction with a fine-tuned transformer ABSA model.
- Add multilingual embedding and sentiment support.
- Containerize the backend and frontend with PostgreSQL (`pgvector`) for multi-user scaling.
- Add background task queues for large-scale batch ingestion.

---

## 🎓 Project Purpose

PulseAI is an academic B.Tech portfolio project demonstrating practical end-to-end Machine Learning, Natural Language Processing, REST API engineering, SQLite persistence, automated testing, and interactive visualization using locally executable open-source tools.

---

## 👨‍💻 Project

**PulseAI — Customer Feedback Intelligence Engine**  
Repository: [Shubham230305/PulseAI--Customer-Feedback-Intelligence-Engine](https://github.com/Shubham230305/PulseAI--Customer-Feedback-Intelligence-Engine)
