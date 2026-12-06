# News Article Processing, Clustering and Classification

## 1. Project Overview

This project implements an end-to-end News Article Processing and Classification pipeline using Artificial Intelligence, Machine Learning, and Natural Language Processing (NLP).

The system collects news articles from multiple online sources, cleans and validates the collected data, generates automatic summaries, extracts textual and semantic features, discovers topic groups through unsupervised clustering, assigns meaningful category labels, and trains transformer-based classification models.

Four classification pipelines were compared. The final selected model is **TF-IDF K-Means + RoBERTa**, which predicts five news categories:

- Entertainment
- Health
- Lifestyle
- Science
- Technology

The project aims to automate news categorization and provide a structured workflow for processing large-scale news datasets.

## 2. Project Objectives

- Collect at least 50,000 news articles from multiple online sources.
- Clean, validate, and remove duplicate records.
- Generate concise article summaries.
- Extract TF-IDF and semantic text representations.
- Compare multiple unsupervised clustering algorithms.
- Generate meaningful cluster labels and manually validate them.
- Train and compare transformer-based classification models.
- Evaluate the selected model using independent test data.

## 3. Technologies and Tools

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
| Groq API | Cluster-label generation |
| Selenium | Browser-based news collection |
| Jupyter Notebook / Google Colab | Experiments and model training |

## 4. System Architecture

The project follows these major processing stages:

1. **Data Scraping:** Collect news articles and metadata from multiple online sources.
2. **Data Cleaning:** Remove invalid records, duplicates, and unwanted text formatting.
3. **Article Summarization:** Generate concise summaries using Google's Gemini API.
4. **Feature Engineering:** Generate TF-IDF, semantic, and hybrid feature representations.
5. **Clustering:** Apply MiniBatch K-Means, DBSCAN, and Agglomerative/Hierarchical clustering.
6. **Cluster Labeling:** Generate meaningful category labels using representative articles and Groq API assistance.
7. **Manual Validation:** Review cluster labels for relevance and incorrect assignments.
8. **Classification:** Train and compare four transformer-based classification pipelines.
9. **Evaluation:** Evaluate models using accuracy, precision, recall, F1-score, and confusion matrices.

## 5. Dataset Information

The recorded project statistics are:

| Dataset Measure | Records |
|---|---:|
| News sources | 40 |
| Raw collection | Approximately 110,000 |
| Cleaned articles | 109,949 |
| Successful summaries | 107,589 |
| Failed / remaining summaries | 2,360 |
| Records used in clustering experiments | 107,589 |

The dataset contains article information such as:

- article_id
- title
- URL
- source
- author
- description
- content
- scraped_at
- content_hash

The project maintains separate datasets for raw collection, cleaning, processing, clustering, and model training.

## 6. Project Directory Structure

The project is organized into the following directories:

```text
Project/
│
├── Scraping/
│   ├── main.py
│   ├── database.py
│   ├── extractor.py
│   ├── feeds.py
│   ├── request_scraper.py
│   ├── selenium_scraper.py
│   └── utils.py
│
├── Scraper_Data/
│   ├── scrapped_data.csv
│   ├── summary.json
│   └── Sample Scrapped Data (1st and Last 20 Records).xlsx
│
├── Data_Clean/
│   ├── main.py
│   ├── config.json
│   └── utils.py
│
├── Clean_Data/
│   ├── clean_data.csv
│   ├── summary.json
│   └── Sample Clean Data (1st and Last 20 Records).xlsx
│
├── Preprocessing/
│   ├── main.py
│   ├── features.py
│   ├── split.py
│   ├── summarizer.py
│   ├── config.json
│   └── summary.json
│
├── Processed_Data/
│   ├── processed_data.csv
│   ├── feature_index.csv
│   ├── summary.json
│   └── features/
│
├── Clustering/
│   ├── main.py
│   ├── cluster.py
│   ├── eval_cluster.py
│   ├── label_cluster.py
│   ├── config.json
│   └── utils.py
│
├── Cluster_Data/
│   ├── hybrid/
│   ├── semantic_only/
│   ├── tfidf_only/
│   ├── labeling/
│   └── cluster_data.csv
│
├── Manually Validated Cluster Data/
│   ├── summary.json
│   └── TFIDF_KMeans_Clusters_Manually_Validated.xlsx
│
├── Train-Test_Data/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── summary.json
│
├── Model/
│   ├── Tfidf K-Means.ipynb
│   └── summary.json
│
├── Model_Result/
│   ├── best_model.pt
│   ├── best_model_hf/
│   ├── model_comparison_summary.json
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── train.txt
│   └── test_report.txt
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: This structure represents the main project directories and selected files. Supporting logs, configuration files, intermediate features, clustering outputs, and checkpoints are maintained within their respective folders.*

## 7. Installation and Environment Setup

### 7.1 Prerequisites

Install the following software before running the project:

- Python 3.12 (recommended project environment)
- pip
- Git
- Google Chrome (for Selenium-based scraping)
- Jupyter Notebook or Google Colab
- A Google Gemini API key
- A Groq API key

Python download:

https://www.python.org/downloads/

### 7.2 Clone or Extract the Project

If using the ZIP archive, extract the project into a suitable directory.

Alternatively, clone the GitHub repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project root:

```bash
cd Project
```

### 7.3 Create a Virtual Environment

On Windows:

```bash
py -3.12 -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 7.4 Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 7.5 Install Dependencies

Install the project dependencies using the provided requirements file:

```bash
pip install -r requirements.txt
```

Verify the installation:

```bash
python --version
pip list
```

**Important:** Use the project's tested dependency versions in `requirements.txt`. Do not install arbitrary versions over the existing environment without checking compatibility.

## 8. API Configuration and Security

The project uses external APIs for automatic summarization and cluster-label generation.

### 8.1 Gemini API

Google Gemini API is used for article summarization.

The final recorded summarization configuration is:

| Parameter | Configuration |
|---|---|
| Model | gemini-3.1-flash-lite |
| Batch size | 20 |
| Workers | 8 |
| Maximum input length | 6,000 characters |
| Summary length | 3–5 sentences |
| Temperature | 0.2 |
| Retry attempts | 4 |

Obtain an API key from:

https://aistudio.google.com/apikey

### 8.2 Groq API

Groq API was used to assist with generating meaningful cluster labels.

The recorded labeling model was:

`openai/gpt-oss-20b`

Obtain an API key from:

https://console.groq.com/keys

### 8.3 Environment Variables

Create a `.env` file in the project root based on `.env.example`.

Example:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

The variable names above are suggested names; they must match the names actually read by the project's scripts and configuration.

Never upload the actual `.env` file or API credentials to GitHub or include them in the final ZIP archive.

Keep `.env.example` with variable names only.

## 9. Running the Project

Run commands from the project root directory after activating the virtual environment and installing the dependencies.

### 9.1 Data Scraping

The scraping implementation is available in:

```text
Scraping/
```

Main entry point:

```bash
python Scraping/main.py
```

The scraper supports multiple collection approaches, including feed-based collection, request-based extraction, and Selenium browser automation.

The collected data is stored in:

```text
Scraper_Data/
```

### 9.2 Data Cleaning

The cleaning implementation is available in:

```text
Data_Clean/
```

Run:

```bash
python Data_Clean/main.py
```

The cleaning stage validates article records, removes invalid and duplicate entries, and normalizes text.

The cleaned dataset is stored in:

```text
Clean_Data/
```

### 9.3 Article Summarization and Feature Engineering

The preprocessing implementation is available in:

```text
Preprocessing/
```

Main entry point:

```bash
python Preprocessing/main.py
```

This stage handles article summarization and feature engineering.

The Gemini API must be configured before running the summarization functionality.

Generated summaries and feature outputs are maintained in the respective processed-data directories.

### 9.4 Clustering and Cluster Labeling

The clustering implementation is available in:

```text
Clustering/
```

Run:

```bash
python Clustering/main.py
```

The clustering experiments compare:

- MiniBatch K-Means
- DBSCAN
- Agglomerative/Hierarchical clustering

The experiments use three feature representations:

- TF-IDF
- Semantic embeddings
- Hybrid features

Cluster results, labels, and evaluation outputs are stored in:

```text
Cluster_Data/
```

Groq API access is required when executing the API-assisted cluster-labeling functionality.

**Note:** Each stage uses its own configuration files. Check the relevant `config.json` before starting a new collection or processing run. Existing datasets and saved outputs should not be overwritten unintentionally.

## 10. Model Training

Four transformer-based classification pipelines were developed and compared.

The selected final experiment is:

**TF-IDF K-Means + RoBERTa**

The associated Google Colab notebook is:

```text
Model/Tfidf K-Means.ipynb
```

To review or execute the notebook:

1. Open Google Colab.
2. Upload or open `Tfidf K-Means.ipynb`.
3. Configure the required dataset paths.
4. Ensure the required dependencies and training data are available.
5. Execute the notebook cells in order.
6. Save the resulting model artifacts and evaluation outputs.

The final dataset split is:

| Dataset | Articles | Percentage |
|---|---:|---:|
| Training | 75,308 | 70% |
| Validation | 16,137 | 15% |
| Testing | 16,138 | 15% |

The validation set is used for checkpoint selection, while the test set is reserved for final evaluation.

The selected model's retained artifacts are stored in:

```text
Model_Result/
```

## 11. Model Comparison and Evaluation

Four classification pipelines were evaluated.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF K-Means + RoBERTa | 93.99% | 0.8901 |
| Semantic K-Means + RoBERTa | 93.04% | 0.8759 |
| Hybrid K-Means + RoBERTa | 94.07% | 0.8982 |
| Hybrid Hierarchical + DistilBERT | 95.539% | 0.9061 |

Although Hybrid Hierarchical + DistilBERT achieved the highest numerical accuracy, it was not selected because manual review identified incorrect and misleading category assignments in its underlying labels.

The final model was selected based on category coverage, evaluation performance, and labeling quality rather than accuracy alone.

### 11.1 Final Selected Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 93.99% |
| Macro Precision | 0.8926 |
| Macro Recall | 0.8878 |
| Macro F1 | 0.8901 |
| Weighted F1 | 0.9399 |

### 11.2 Final Categories

The selected model predicts five categories:

1. Entertainment
2. Health
3. Lifestyle
4. Science
5. Technology

The model's evaluation reports and confusion matrix are available in `Model_Result/`.

## 12. Reproducibility and Data Management

The project preserves separate outputs for each processing stage.

Important reproducibility practices include:

- Configuration files are maintained separately.
- Raw and cleaned datasets are preserved independently.
- Processing and feature-generation checkpoints support resumable operations.
- Training, validation, and testing datasets are maintained separately.
- Model checkpoints and evaluation reports are preserved.
- API credentials are managed through environment variables.
- Temporary Python cache files and virtual environments are excluded from the submission.

For large CSV datasets, sample Excel files are also provided to facilitate quick inspection.

## 13. Troubleshooting

### Python or pip Not Recognized

Verify Python installation:

```bash
python --version
```

Use the Python launcher if required:

```bash
py -3.12 --version
```

### Missing Dependencies

Activate the virtual environment and execute:

```bash
pip install -r requirements.txt
```

### API Authentication Errors

Check that the correct API keys are configured in the environment and that the variable names match the project scripts.

### Selenium Browser Issues

Ensure Google Chrome is installed and the Selenium browser setup is compatible with the installed browser version.

### Memory Errors

Large datasets and high-dimensional feature matrices require sufficient RAM or GPU resources. Use the project's batch-processing and checkpointing configurations where applicable.

### Missing Dataset Files

Verify that the expected CSV files exist in their respective directories and that the paths specified in the configuration files are correct.

## 14. Limitations

- The dataset contains an imbalance, particularly a high proportion of Technology articles.
- A total of 2,360 records remained unsuccessful during summarization.
- The final summarization provider is proprietary rather than an open-source model.
- Some DBSCAN configurations generated excessive noise or collapsed into a single cluster.
- Complete per-representation DBSCAN metrics were not preserved.
- Classification performance depends on the quality and consistency of cluster-derived labels.
- Further improvements are possible in out-of-scope article handling and topic balance.

## 15. Future Improvements

Potential future improvements include:

- Improving category balance.
- Refining DBSCAN parameter selection.
- Expanding manual cluster-label validation.
- Improving classification of unseen and out-of-scope news.
- Preserving complete clustering metrics for each representation.
- Evaluating the final classifier on articles from additional news sources.

## 16. Conclusion

This project implements a complete news article processing workflow, from multi-source data collection to supervised news classification.

Three feature representations and multiple clustering algorithms were investigated, followed by the development and comparison of four transformer-based classification pipelines.

The final selected model, **TF-IDF K-Means + RoBERTa**, predicts five news categories and achieved 93.99% test accuracy, 0.8901 macro F1-score, and 0.9399 weighted F1-score.

The project demonstrates how NLP, unsupervised learning, transformer-based classification, and automated data processing can be combined to organize large-scale news content.

---

**Project:** End-to-End News Article Processing, Clustering and Classification

**Final Selected Classifier:** TF-IDF K-Means + RoBERTa

**Dataset:** 107,589 successfully summarized articles

**Final Categories:** Entertainment, Health, Lifestyle, Science, Technology
