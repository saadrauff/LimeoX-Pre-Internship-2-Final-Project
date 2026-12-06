# News Article Processing, Clustering and Classification

## Repository & Submission Guide

Welcome to the official repository of the **News Article Processing, Clustering and Classification** project, developed as part of the **LimeoX Pre-Internship 2** program by **Muhammad Saad Rauf**.

This project implements a complete Natural Language Processing (NLP) pipeline that collects news articles from multiple online sources, cleans and summarizes the collected data, discovers meaningful topic groups through unsupervised clustering, validates category labels, and trains transformer-based models for automated news classification.

---

## 1. Repository Contents & Submission Package

This submission consists of three main components:

### 1.1 Project Folder (`Project/`)

The `Project/` directory contains the main implementation of the complete news processing and classification system.

It includes:

- Python source code for scraping, cleaning, preprocessing, clustering, and classification.
- Configuration files and project requirements.
- Raw and cleaned news datasets.
- Processed datasets and feature information.
- Clustering outputs and generated category labels.
- Manually validated cluster datasets.
- Training, validation, and testing datasets.
- Model training notebook.
- Model evaluation results, comparison summaries, and visualization plots.
- The selected fine-tuned RoBERTa model in Hugging Face format.

The project is organized into separate directories according to the stages of the pipeline, making the implementation easier to understand, reproduce, and maintain.

### 1.2 Project Report

A comprehensive technical report is included in the submission package.

It documents:

- Introduction and project objectives.
- Problem statement.
- System architecture and workflow.
- Data collection methodology.
- Data cleaning and preprocessing.
- Automatic article summarization.
- Feature extraction and representation.
- Unsupervised clustering experiments.
- Cluster labeling and manual validation.
- Supervised transformer model training.
- Model evaluation and comparison.
- Confusion matrix analysis.
- Final model selection and conclusions.

### 1.3 Complete Project Archive

**Archive Name:** `Complete Project (Project+Report+README).zip`

**Archive Size:** Approximately 2.41 GB

The complete project archive is hosted on Google Drive because its size exceeds GitHub's single-file upload limit.

The archive packages the complete Project/ directory together with the Project Report and README in a single downloadable ZIP.

- The complete `Project/` directory.
- Project Report.
- README documentation.

**Download:** [Download Complete Project Archive (Project + Report + README) from Google Drive](https://drive.google.com/file/d/11mRh6hH15WoiFsdHQo4IbX75B6Sieye4/view?usp=sharing)

---

## 2. Project Overview

This project develops an end-to-end automated news article processing and classification system using Artificial Intelligence, Machine Learning, and Natural Language Processing.

The system collects news articles from multiple online sources, cleans and validates the collected data, generates automatic summaries, extracts textual and semantic features, discovers topic groups through unsupervised clustering, assigns meaningful category labels, and trains transformer-based classification models.

Four classification pipelines were comparatively evaluated. Based on the experimental results and category-label quality, **TF-IDF K-Means + RoBERTa** was selected as the final model.

The selected model predicts the following five news categories:

1. Entertainment
2. Health
3. Lifestyle
4. Science
5. Technology

The main objective is to automate news categorization and establish a structured and scalable workflow for processing large-scale news datasets.

---

## 3. Project Objectives

- Collect at least 50,000 news articles from multiple online sources.
- Clean, validate, and remove duplicate records.
- Generate concise article summaries.
- Extract TF-IDF and semantic text representations.
- Compare multiple unsupervised clustering approaches.
- Generate meaningful cluster labels.
- Manually validate cluster assignments and category quality.
- Prepare training, validation, and testing datasets.
- Train and compare transformer-based classification models.
- Evaluate the selected model using independent test data.
- Develop a reusable automated news classification pipeline.

---

## 4. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas and NumPy | Data processing and numerical operations |
| Scikit-learn | Feature extraction and clustering |
| TF-IDF | Statistical text representation |
| Sentence Transformers | Semantic embeddings |
| MiniBatch K-Means | Centroid-based clustering |
| DBSCAN | Density-based clustering |
| Agglomerative Clustering | Hierarchical clustering |
| RoBERTa | Final supervised classification |
| Hugging Face Transformers | Transformer model implementation |
| PyTorch | Model training and inference |
| Google Gemini API | Automatic article summarization |
| Groq API | Cluster-label generation assistance |
| Selenium | Browser-based news collection |
| Jupyter Notebook | Model experimentation |
| Google Colab | GPU-based model training |

---

## 5. System Architecture

The project follows a sequential processing pipeline consisting of the following stages:

1. **Data Scraping:** Collect news articles and metadata from multiple online sources using automated scraping techniques.
2. **Data Cleaning:** Remove invalid records, duplicate articles, and unwanted text formatting.
3. **Article Summarization:** Generate concise article summaries using Google's Gemini API.
4. **Feature Engineering:** Extract TF-IDF, semantic, and hybrid feature representations.
5. **Clustering:** Apply different unsupervised clustering approaches to discover groups of related articles.
6. **Cluster Labeling:** Generate meaningful category labels using representative articles and Groq API assistance.
7. **Manual Validation:** Review cluster labels and article assignments to improve category quality.
8. **Classification:** Train and compare four transformer-based classification pipelines.
9. **Evaluation:** Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrices.

---

## 6. Dataset Information

The project collected and processed a large-scale news dataset.

| Dataset Measure | Records |
|---|---:|
| News Sources | 40 |
| Raw Collection | Approximately 110,000 |
| Cleaned Articles | 109,949 |
| Successful Summaries | 107,589 |
| Failed / Remaining Summaries | 2,360 |
| Records Used in Clustering Experiments | 107,589 |

The collected dataset contains the following information:

- `article_id`
- `title`
- `URL`
- `source`
- `author`
- `description`
- `content`
- `scraped_at`
- `content_hash`

Separate datasets are maintained for raw collection, cleaning, preprocessing, clustering, and model training to ensure proper organization and traceability throughout the pipeline.

---

## 7. Project Directory Structure & Explanation

The `Project/` folder is the central implementation directory of this repository. It contains the source code, datasets, intermediate processing outputs, model training resources, and evaluation results.

Each directory represents a specific stage of the project.

### 7.1 Scraping/

Contains the implementation of the automated news collection system.

| File | Description |
|---|---|
| `main.py` | Main scraping execution script |
| `database.py` | Database and checkpoint management |
| `extractor.py` | Article content extraction |
| `feeds.py` | News feed and source management |
| `request_scraper.py` | Request-based scraping |
| `selenium_scraper.py` | Browser-based scraping |
| `utils.py` | Shared scraping utilities |

### 7.2 Scraper_Data/

Stores the collected news articles and scraping-related outputs.

- `scrapped_data.csv` – Raw scraped news dataset.
- `summary.json` – Scraping statistics and execution summary.
- `Sample Scrapped Data (1st and Last 20 Records).xlsx` – Sample containing the first and last 20 records.

### 7.3 Data_Clean/

Contains the source code responsible for cleaning and validating the collected dataset.

- `main.py` – Main cleaning execution script.
- `config.json` – Cleaning configuration.
- `utils.py` – Cleaning and validation utilities.

### 7.4 Clean_Data/

Stores the cleaned dataset and its corresponding summary.

- `clean_data.csv` – Final cleaned news dataset.
- `summary.json` – Cleaning statistics.
- `Sample Clean Data (1st and Last 20 Records).xlsx` – Sample containing the first and last 20 records.

### 7.5 Preprocessing/

Contains the preprocessing and feature engineering implementation.

- `main.py` – Main preprocessing pipeline.
- `features.py` – Text feature extraction.
- `split.py` – Dataset preparation and splitting.
- `summarizer.py` – Article summarization functionality.
- `config.json` – Preprocessing configuration.
- `summary.json` – Preprocessing statistics.

### 7.6 Processed_Data/

Stores the processed dataset and feature-related outputs.

- `processed_data.csv` – Processed article dataset.
- `feature_index.csv` – Feature indexing information.
- `summary.json` – Processing summary.
- `features/` – Generated feature representations.

### 7.7 Clustering/

Contains the implementation of unsupervised clustering experiments.

- `main.py` – Main clustering pipeline.
- `cluster.py` – Clustering algorithm implementation.
- `eval_cluster.py` – Clustering evaluation.
- `label_cluster.py` – Cluster labeling functionality.
- `config.json` – Clustering configuration.
- `utils.py` – Shared clustering utilities.

### 7.8 Cluster_Data/

Stores the generated clustering outputs and category-labeling information.

- `hybrid/` – Hybrid feature-based clustering outputs.
- `semantic_only/` – Semantic feature-based clustering outputs.
- `tfidf_only/` – TF-IDF-based clustering outputs.
- `labeling/` – Generated cluster-label information.
- `cluster_data.csv` – Consolidated clustering dataset.

### 7.9 Manually Validated Cluster Data/

Contains the manually reviewed and validated clustering results.

- `summary.json` – Manual validation statistics and summary.
- `TFIDF_KMeans_Clusters_Manually_Validated.xlsx` – Manually validated TF-IDF K-Means cluster assignments.

This stage helps improve the reliability of category labels before supervised model training.

### 7.10 Train-Test_Data/

Contains the datasets prepared for supervised model development.

- `train.csv` – Training dataset.
- `val.csv` – Validation dataset.
- `test.csv` – Independent testing dataset.
- `summary.json` – Dataset splitting statistics.

These datasets are used to train, validate, and evaluate the classification models.

### 7.11 Model/

Contains the model experimentation and training resources.

- `Tfidf K-Means.ipynb` – Main notebook for training and evaluating the selected TF-IDF K-Means + RoBERTa pipeline.
- `summary.json` – Selected model configuration, training information, and experimental summary.

### 7.12 Model_Result/

Contains the selected trained model and its evaluation outputs.

| File / Directory | Description |
|---|---|
| `best_model_hf/` | Selected fine-tuned RoBERTa model in Hugging Face format |
| `model_comparison_summary.json` | Comparative results of the classification experiments |
| `confusion_matrix.png` | Confusion matrix of model predictions |
| `training_curves.png` | Training and validation performance curves |
| `train.txt` | Training-related output |
| `test_report.txt` | Final test evaluation report |

The `best_model_hf/` directory contains the primary trained model weights and associated configuration files required for model loading and inference.

### 7.13 Root-Level Files

| File | Description |
|---|---|
| `requirements.txt` | Required Python dependencies |
| `.env.example` | Example environment variable configuration |
| `.gitignore` | Specifies files and directories excluded from Git |

---

## 8. Classification Experiments and Final Model Selection

Four transformer-based classification pipelines were developed and comparatively evaluated using the prepared news dataset.

The experiments explored different feature representations and clustering approaches to generate category labels for supervised learning.

The final selected approach is:

**TF-IDF K-Means + RoBERTa**

It was selected after comparing the experimental pipelines, considering classification performance, category consistency, and the quality of manually validated labels.

The selected pipeline uses:

- TF-IDF-based textual feature representation.
- K-Means clustering for discovering article groups.
- Manual validation of generated category assignments.
- RoBERTa for supervised news classification.

The final model predicts five categories:

| Category ID | Category |
|---:|---|
| 0 | Entertainment |
| 1 | Health |
| 2 | Lifestyle |
| 3 | Science |
| 4 | Technology |

The selected model and its evaluation outputs are available in `Project/Model_Result/`.

---

## 9. Model Evaluation

The selected model was evaluated using an independent test dataset.

The evaluation process includes:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion matrix
- Training and validation curves

The comparative experimental results are documented in `model_comparison_summary.json`, while the final test evaluation is available in `test_report.txt`.

The confusion matrix and training curves are also included in the `Model_Result/` directory for visual analysis.

---

## 10. Installation and Configuration

### Requirements

- Python 3.10 or later.
- Python 3.12 (tested environment).
- Git.
- Required Python packages listed in `requirements.txt`.
- API credentials for the relevant external services when running summarization or automated cluster labeling.

### Step 1: Clone the Repository

```bash
git clone https://github.com/hafizsaad2003/LimeoX-Pre-Internship-2-Final-Project.git
```

### Step 2: Navigate to the Project Directory

```bash
cd LimeoX-Pre-Internship-2-Final-Project/Project
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file using `.env.example` as a reference.

Add the required API credentials to the local `.env` file.

**Important:** Actual API keys are not included in the GitHub repository. Never upload private API credentials.

### Step 5: Explore the Project

The implementation is organized into separate directories for each pipeline stage. Refer to the corresponding Python scripts and configuration files to understand and execute individual stages.

The selected model training notebook is available at:

```text
Model/Tfidf K-Means.ipynb
```

The trained model is available at:

```text
Model_Result/best_model_hf/
```

---


## 11. Conclusion

This project demonstrates an end-to-end approach to automated news article processing and classification using NLP, unsupervised machine learning, and transformer-based models.

It combines automated data collection, cleaning, summarization, feature engineering, clustering, manual validation, and supervised classification into a structured pipeline.

After comparatively evaluating four classification pipelines, **TF-IDF K-Means + RoBERTa** was selected as the final approach for classifying news articles into five categories: Entertainment, Health, Lifestyle, Science, and Technology.

The repository provides the implementation, datasets, model resources, evaluation results, and documentation required to understand the project, while the Google Drive archive provides the complete packaged submission, including the Project folder, Project Report, and README.

---

**Project:** News Article Processing, Clustering and Classification

**Submitted By:** Muhammad Saad Rauf

**Program:** LimeoX Pre-Internship 2

**GitHub Repository:** https://github.com/hafizsaad2003/LimeoX-Pre-Internship-2-Final-Project

**Complete Project Archive:** Available through the Google Drive link provided above & below.
     (https://drive.google.com/file/d/11mRh6hH15WoiFsdHQo4IbX75B6Sieye4/view?usp=sharing)
