
<div align="center">

# 🛡️ SpamGuard AI

### End-to-End SMS Spam Detection Platform

An intelligent SMS classification platform powered by Natural Language Processing, Machine Learning and a modular full-stack architecture.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_Application-16a34a?style=for-the-badge)](https://spamguard-frontend.onrender.com)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-000000?style=flat-square&logo=render&logoColor=white)

![Accuracy](https://img.shields.io/badge/Test_Accuracy-97.87%25-success)
![Precision](https://img.shields.io/badge/Precision-98.23%25-blue)
![Recall](https://img.shields.io/badge/Recall-84.73%25-orange)
![F1 Score](https://img.shields.io/badge/F1_Score-90.98%25-purple)

</div>

---

## 🚀 Live Demo

**Website:** [https://spamguard-frontend.onrender.com](https://spamguard-frontend.onrender.com)


---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Performance](#model-performance)
- [System Architecture](#system-architecture)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [API Documentation](#api-documentation)
- [Bulk CSV Classification](#bulk-csv-classification)
- [Database Design](#database-design)
- [Cloud Deployment](#cloud-deployment)
- [Model Retraining](#model-retraining)
- [Security and Privacy](#security-and-privacy)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)
- [Developer](#developer)

---

## Overview

SpamGuard AI is an end-to-end machine learning application designed to classify SMS messages as spam or legitimate using Natural Language Processing (NLP) and supervised machine learning.

The system utilizes an optimized Support Vector Machine (SVM) classifier combined with TF-IDF feature extraction to identify spam patterns in text messages.

The project extends a traditional SMS spam classifier into a full-stack application featuring a dedicated REST API, interactive frontend, bulk message classification, database integration, analytics, Docker containerization and cloud deployment.

### Project Highlights

- Achieved 97.87% accuracy on the evaluated test dataset.
- Evaluated five machine learning classification algorithms.
- Implemented stratified 5-fold cross-validation.
- Optimized model parameters using GridSearchCV.
- Developed independent frontend and backend services.
- Integrated SQLite for optional prediction history.
- Containerized the application using Docker.
- Deployed both services on Render.

---

## Features

### Single Message Classification

- Real-time SMS spam classification.
- Spam and Not Spam predictions.
- Estimated class probabilities.
- Interactive probability gauges.
- Built-in sample messages.
- NLP preprocessing details.

### Bulk CSV Classification

- Upload CSV files containing multiple messages.
- Dynamically select the message column.
- Classify up to 5,000 messages per request.
- Automatically skip empty messages.
- Search and filter classification results.
- Download complete or filtered predictions.
- Visualize spam and non-spam distributions.

### Analytics Dashboard

- Total analyzed messages.
- Spam and non-spam counts.
- Spam detection rate.
- Interactive charts and visualizations.
- Historical prediction trends when history is enabled.

### Prediction History

- SQLite database integration.
- Optional prediction storage.
- Search and filter historical records.
- Export prediction history.
- Delete individual predictions.
- Clear prediction history.

### Backend Services

- FastAPI REST API.
- Pydantic request validation.
- Single and bulk prediction endpoints.
- Model information endpoint.
- Backend health monitoring.
- Interactive Swagger documentation.

### Deployment

- Docker containerization.
- Separate frontend and backend containers.
- Docker Compose orchestration.
- Environment-based configuration.
- Render cloud deployment.

> Prediction history and historical analytics are intended for local use. History is disabled in the public deployment for privacy.

---

## Model Performance

The optimized Support Vector Machine classifier was evaluated on a test dataset containing 1,034 SMS messages.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **97.87%** |
| Precision | **98.23%** |
| Recall | **84.73%** |
| F1 Score | **90.98%** |

### Confusion Matrix

| Actual / Predicted | Not Spam | Spam |
|---|---:|---:|
| Not Spam | 901 | 2 |
| Spam | 20 | 111 |

### Evaluation Summary

| Metric | Count |
|---|---:|
| Total Test Samples | 1,034 |
| Correct Predictions | 1,012 |
| Incorrect Predictions | 22 |
| True Positives | 111 |
| True Negatives | 901 |
| False Positives | 2 |
| False Negatives | 20 |

The model demonstrates high precision, with relatively few legitimate messages incorrectly classified as spam.

Improving recall remains an important objective to reduce the number of missed spam messages.

These metrics represent performance on the evaluated dataset and do not guarantee equivalent performance on real-world messages. The test partition was also used during earlier project evaluation.

### Model Comparison

Five machine learning algorithms were evaluated using stratified 5-fold cross-validation.

| Algorithm | Classification Approach |
|---|---|
| Multinomial Naive Bayes | Probabilistic classification |
| Logistic Regression | Linear classification |
| Support Vector Machine | Maximum-margin classification |
| Random Forest | Ensemble learning |
| XGBoost | Gradient boosting |

Support Vector Machine was selected based on its cross-validation F1 performance.

### Experimental Results

- [Model Comparison Graph](model_comparison.png)
- [Model Comparison Results](model_comparison.csv)
- [Hyperparameter Tuning Results](tuning_results.csv)

---

## System Architecture

SpamGuard AI follows a modular client-server architecture that separates the user interface, backend services, machine learning inference and optional database storage.

### Application Workflow

1. The user enters an SMS message or uploads a CSV file through the Streamlit frontend.
2. The API client sends an HTTP request to the FastAPI backend.
3. FastAPI validates the incoming request.
4. The ML engine performs NLP preprocessing.
5. The TF-IDF vectorizer converts processed text into numerical features.
6. The optimized SVM classifier generates predictions and estimated probabilities.
7. Predictions are optionally stored in SQLite when history is enabled.
8. The backend returns a JSON response.
9. The frontend displays classification results and interactive visualizations.

### Architecture Components

| Component | Responsibility |
|---|---|
| Streamlit Frontend | User interaction and visualization |
| API Client | Frontend-backend communication |
| FastAPI Backend | Request validation and REST endpoints |
| ML Engine | Text preprocessing and model inference |
| TF-IDF Vectorizer | Numerical feature extraction |
| SVM Classifier | SMS spam classification |
| SQLite | Optional prediction history storage |
| Plotly | Interactive charts and gauges |
| Docker | Application containerization |
| Render | Cloud hosting |

The separation of frontend and backend allows both services to be developed, maintained and deployed independently.

---

## Machine Learning Pipeline

The machine learning workflow consists of data preparation, natural language processing, feature extraction, model selection, optimization and deployment.

### 1. Dataset Preparation

The SMS dataset contains text messages categorized as ham or spam.

Data preparation includes:

- Removing missing values.
- Removing duplicate messages.
- Encoding categorical labels.
- Creating a stratified training and testing split.

| Category | Encoded Label |
|---|---:|
| Ham / Not Spam | 0 |
| Spam | 1 |

### 2. Natural Language Processing

Text preprocessing is implemented using NLTK.

The preprocessing steps include:

1. Lowercase conversion.
2. Word tokenization.
3. Removal of non-alphanumeric tokens.
4. English stopword removal.
5. Porter stemming.
6. Reconstruction of processed text.

### 3. Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) transforms processed SMS messages into numerical feature vectors.

TF-IDF assigns importance to words based on their frequency within a document and their relative frequency across the training corpus.

The vectorizer is fitted on training data within the evaluation pipeline to reduce data leakage.

### 4. Model Selection

Five machine learning classifiers are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1 Score

Stratified 5-fold cross-validation is used to evaluate model performance.

Support Vector Machine is selected based on its cross-validation F1 score.

### 5. Hyperparameter Optimization

GridSearchCV is used to optimize the SVM classifier and TF-IDF vectorizer.

| Hyperparameter | Values Explored |
|---|---|
| SVM C | 0.1, 1, 10, 100 |
| Kernel | Linear, RBF |
| Gamma | Scale, Auto |
| Maximum Features | 3000, 5000 |
| N-gram Range | Unigrams, Unigrams + Bigrams |

The conditional parameter search evaluates 22 combinations using 5-fold cross-validation, resulting in 110 cross-validation fits.

The selected model is refitted with probability estimation enabled.

### 6. Model Evaluation

The trained model is evaluated using:

- Accuracy score.
- Precision score.
- Recall score.
- F1 score.
- Confusion matrix.
- Classification report.

### 7. Model Serialization

The trained model and vectorizer are saved using Python pickle serialization.

Inference artifacts:

- `tuned_model.pkl`
- `tuned_vectorizer.pkl`

An alternative serialized pipeline is available in:

- `tuned_pipeline.pkl`

### 8. Model Deployment

The trained model is integrated into the FastAPI backend and accessed through REST API endpoints.

The frontend and backend are containerized using Docker and deployed independently on Render.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Natural Language Processing | NLTK, TF-IDF |
| Data Processing | Pandas, NumPy |
| Model Optimization | GridSearchCV |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, HTML, CSS |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Database | SQLite |
| API Communication | REST API, Requests |
| Configuration | Python-dotenv |
| Containerization | Docker, Docker Compose |
| Cloud Deployment | Render |
| Version Control | Git, GitHub |
| Development Tools | VS Code, Jupyter Notebook |

---

## Project Structure

Key files in the repository:

```text
SpamGuard-AI/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── api.py
├── api_client.py
├── ml_engine.py
├── database.py
├── dashboard.py
│
├── train_model.py
├── compare_models.py
├── tune_model.py
│
├── tuned_model.pkl
├── tuned_vectorizer.pkl
├── tuned_pipeline.pkl
│
├── spam.csv
├── sample_messages.csv
│
├── model_comparison.csv
├── model_comparison.png
├── tuning_results.csv
│
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── .dockerignore
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Core Application Files

| File | Description |
|---|---|
| `app.py` | Streamlit frontend and user interface |
| `api.py` | FastAPI backend and REST endpoints |
| `api_client.py` | Frontend-backend communication |
| `ml_engine.py` | NLP preprocessing and model inference |
| `database.py` | SQLite database operations |
| `dashboard.py` | Prediction history and analytics |
| `train_model.py` | Initial model training |
| `compare_models.py` | Machine learning algorithm comparison |
| `tune_model.py` | Hyperparameter optimization |
| `Dockerfile.backend` | Backend container configuration |
| `Dockerfile.frontend` | Frontend container configuration |
| `docker-compose.yml` | Multi-container orchestration |
| `requirements.txt` | Python dependencies |

---

## Installation

The application can be executed using Docker or a standard Python virtual environment.

### Option 1: Docker (Recommended)

#### Prerequisites

- Git
- Docker Desktop or Docker Engine
- Docker Compose

#### Clone the Repository

```bash
git clone https://github.com/Harsh-Malik45/SpamGuard-AI.git
cd SpamGuard-AI
```

Authenticated GitHub access is required if the repository is private.

#### Build and Start Containers

```bash
docker compose up -d --build
```

Docker builds the frontend and backend images, installs dependencies, configures networking and starts both services.

#### Verify Container Status

```bash
docker compose ps
```

#### Access the Application

| Service | Local URL |
|---|---|
| Frontend | http://localhost:8501 |
| Backend | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

#### Useful Docker Commands

```bash
# Build Docker images
docker compose build

# Start containers
docker compose up -d

# Check container status
docker compose ps

# View backend logs
docker compose logs backend

# View frontend logs
docker compose logs frontend

# Restart containers
docker compose restart

# Stop containers
docker compose down
```

---

### Option 2: Manual Installation

#### Prerequisites

- Python 3.14
- Git
- pip

Use dependency versions compatible with the serialized model artifacts.

#### Step 1: Clone the Repository

```bash
git clone https://github.com/Harsh-Malik45/SpamGuard-AI.git
cd SpamGuard-AI
```

#### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows CMD:

```cmd
venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

#### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

#### Step 4: Download NLTK Resources

```bash
python -m nltk.downloader punkt punkt_tab stopwords
```

#### Step 5: Configure Environment Variables

Create a `.env` file using `.env.example`.

Windows CMD:

```cmd
copy .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Environment configuration:

```env
API_BASE_URL=http://127.0.0.1:8000
ENABLE_HISTORY=false
```

For private local testing, prediction history can optionally be enabled using `ENABLE_HISTORY=true`.

#### Step 6: Start the Backend

Open the first terminal:

```bash
python -m uvicorn api:app --reload
```

#### Step 7: Start the Frontend

Open another terminal and activate the virtual environment.

```bash
streamlit run app.py
```

Access the application at:

http://localhost:8501

Both terminals must remain running during manual local execution.

---

## API Documentation

SpamGuard AI provides a REST API developed using FastAPI.

**Base URL:** `https://spamguard-ai-mbm7.onrender.com`

**Interactive Documentation:** [Swagger UI](https://spamguard-ai-mbm7.onrender.com/docs)

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Backend health status |
| GET | `/model-info` | Model configuration and metrics |
| POST | `/predict` | Single message classification |
| POST | `/predict/bulk` | Bulk message classification |
| GET | `/history` | Retrieve prediction history |
| GET | `/analytics` | Retrieve historical statistics |
| DELETE | `/history/{prediction_id}` | Delete a prediction |
| DELETE | `/history?confirm=true` | Clear prediction history |

History-related endpoints are intended for local environments with history enabled.

### Single Message Prediction

**Endpoint:** `POST /predict`

Request body:

```json
{
  "message": "Congratulations! You have won a free prize.",
  "save_history": false
}
```

Illustrative response:

```json
{
  "message": "Congratulations! You have won a free prize.",
  "processed_text": "congratul free prize",
  "prediction": "Spam",
  "label": 1,
  "spam_probability": 98.25,
  "ham_probability": 1.75,
  "feature_shape": [1, 3000],
  "saved_to_history": false
}
```

Actual probabilities and feature dimensions depend on the trained model.

### Bulk Message Prediction

**Endpoint:** `POST /predict/bulk`

Request body:

```json
{
  "messages": [
    "Congratulations! Claim your free prize.",
    "Are you coming to college tomorrow?",
    "Please send me the Python notes."
  ],
  "save_history": false
}
```

The response includes:

- Total analyzed messages.
- Spam and non-spam counts.
- Spam rate.
- Individual classification results.
- Estimated class probabilities.
- History storage status.

### Health Check

**Endpoint:** `GET /health`

Expected response when the backend is healthy:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "history_enabled": false
}
```

All endpoints can be tested using the interactive Swagger documentation.

---

## Bulk CSV Classification

SpamGuard AI supports classification of multiple SMS messages through CSV file uploads.

### Example CSV Format

```csv
message
"Congratulations! Claim your free prize."
"Are you coming to college tomorrow?"
"Please send me the Python notes."
"You have won a free holiday."
```

### Usage

1. Navigate to the Bulk Analysis page.
2. Upload a CSV file.
3. Select the message column.
4. Analyze the messages.
5. Explore classification results and charts.
6. Search or filter predictions.
7. Download the classified CSV file.

A sample dataset is available in the repository:

[Sample Messages CSV](sample_messages.csv)

---

## Database Design

SQLite is used for optional prediction history and historical analytics.

### Predictions Table

| Column | Data Type | Description |
|---|---|---|
| id | INTEGER | Unique prediction identifier |
| message | TEXT | Original SMS message |
| prediction | TEXT | Classification result |
| spam_probability | REAL | Estimated spam percentage |
| ham_probability | REAL | Estimated non-spam percentage |
| source | TEXT | Single or bulk prediction |
| created_at | TEXT | Prediction timestamp |

### Database Operations

- Store individual predictions.
- Store bulk predictions.
- Retrieve prediction history.
- Calculate historical statistics.
- Delete individual records.
- Clear prediction history.

The database is generated locally and excluded from Git version control.

Prediction history is disabled in the public deployment because the current implementation does not provide individual user authentication or data isolation.

---

## Cloud Deployment

SpamGuard AI is containerized using Docker and deployed on Render as two independent web services.

### Deployment Configuration

| Configuration | Frontend | Backend |
|---|---|---|
| Hosting Platform | Render | Render |
| Runtime | Docker | Docker |
| Dockerfile | Dockerfile.frontend | Dockerfile.backend |
| Application Port | 8501 | 8000 |
| Health Check | `/_stcore/health` | `/health` |
| Prediction History | Disabled | Disabled |

### Deployment Workflow

1. Application source code is maintained on GitHub.
2. Render retrieves the application source code.
3. Separate Docker images are built for the frontend and backend.
4. Required Python dependencies are installed.
5. The FastAPI backend loads the trained model.
6. The Streamlit frontend connects to the backend through its configured API URL.
7. Render exposes the application through a public HTTPS endpoint.

### Local Networking

During local Docker Compose execution, the frontend communicates with the backend through Docker's internal service network:

```env
API_BASE_URL=http://backend:8000
```

### Cloud Configuration

In the cloud environment, the frontend communicates with the hosted backend through HTTPS.

Backend environment variables:

```env
ENABLE_HISTORY=false
PORT=8000
```

Frontend environment variables:

```env
API_BASE_URL=https://spamguard-ai-mbm7.onrender.com
ENABLE_HISTORY=false
PORT=8501
```

Environment-based configuration allows the application to switch between local and cloud environments without modifying the application logic.

---

## Model Retraining

The repository includes scripts for reproducing the machine learning development workflow.

### Train the Initial Model

```bash
python train_model.py
```

### Compare Machine Learning Algorithms

```bash
python compare_models.py
```

### Perform Hyperparameter Optimization

```bash
python tune_model.py
```

The tuning process generates:

- `tuned_model.pkl`
- `tuned_vectorizer.pkl`
- `tuned_pipeline.pkl`
- `tuning_results.csv`

After updating the model artifacts, restart the backend or rebuild the Docker containers.

```bash
docker compose up -d --build
```

---

## Security and Privacy

The application incorporates the following security and privacy considerations:

- Environment-based configuration.
- Input validation using Pydantic.
- Message length and bulk request limits.
- Optional prediction history.
- History disabled in public deployment.
- Private environment files excluded from Git.
- Local database files excluded from Git.
- CSV formula injection precautions in bulk exports.

Users should avoid submitting confidential messages, passwords, verification codes or personally identifying information.

Only trusted pickle model artifacts should be loaded.

SpamGuard AI is an educational prototype. Additional authentication, authorization, rate limiting and user-specific data isolation are required before broader production use.

---

## Limitations

- The model is primarily trained on English SMS messages.
- Classification results may contain false positives and false negatives.
- Estimated probabilities do not guarantee message safety.
- Performance may vary across languages and changing spam patterns.
- Free cloud hosting may introduce cold-start delays and resource limitations.

A message classified as Not Spam should not automatically be considered safe.

---

## Future Improvements

- Improve spam detection recall.
- Evaluate the model on a fresh independent dataset.
- Support multilingual SMS classification.
- Extend classification to email spam.
- Explore transformer-based NLP models.
- Implement user authentication and authorization.
- Introduce user-specific prediction history.
- Integrate PostgreSQL for scalable storage.
- Add automated API and machine learning tests.
- Implement CI/CD using GitHub Actions.
- Introduce model monitoring and drift detection.
- Optimize inference latency and cloud resource usage.

---

## Learning Outcomes

This project demonstrates practical experience in:

- End-to-end machine learning development.
- Natural Language Processing.
- Text feature engineering.
- Supervised machine learning.
- Model selection and evaluation.
- Cross-validation and hyperparameter optimization.
- Model serialization.
- REST API development.
- Frontend-backend integration.
- Database management.
- Interactive data visualization.
- Docker containerization.
- Multi-container application orchestration.
- Cloud deployment.
- Git and GitHub version control.

---

## Acknowledgements

This project builds upon the original SMS Spam Classifier project and educational machine learning tutorials developed by [CampusX](https://github.com/campusx-official).

The original commits are retained in the Git history to preserve attribution and acknowledge the initial learning foundation.

### Project Extensions

SpamGuard AI extends the original implementation through:

- Multiple machine learning algorithm comparisons.
- Stratified 5-fold cross-validation.
- SVM hyperparameter optimization.
- Optimized model deployment.
- Bulk CSV classification.
- FastAPI REST backend.
- SQLite database integration.
- Prediction history management.
- Interactive analytics dashboard.
- Redesigned Streamlit frontend.
- Environment-based privacy configuration.
- Docker containerization and orchestration.
- Render cloud deployment.


---

## Developer

<div align="center">

### Harsh Malik

Machine Learning | Python | NLP | Backend Development

[![GitHub](https://img.shields.io/badge/GitHub-Harsh--Malik45-181717?style=for-the-badge&logo=github)](https://github.com/Harsh-Malik45)

---

If you find this project useful, consider giving the repository a ⭐.

**SpamGuard AI — Think Before You Trust.**

</div>
