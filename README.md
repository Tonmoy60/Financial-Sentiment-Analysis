# Financial Sentiment Analysis

A natural-language-processing project that classifies financial news headlines as **positive**, **neutral**, or **negative** and compares classical machine-learning models with transformer-based approaches.

The repository includes a financial-news dataset, an end-to-end Jupyter notebook, a project proposal, and a presentation poster.

## Project overview

Financial headlines often express sentiment through domain-specific language. This project explores how different NLP approaches perform on short financial news headlines, comparing TF-IDF-based classical classifiers with BERT-family transformer models.

### Research questions

- How well do classical machine-learning models classify financial headline sentiment?
- Do transformer-based approaches improve performance on this dataset?
- How do the models compare across accuracy, macro precision, macro recall, and macro F1-score?

## Dataset

The repository includes `Dataset/all-data.csv`.

The notebook loads the CSV as two columns: sentiment label and news headline. The observed dataset contains **4,846 labelled headlines**:

| Sentiment | Number of examples |
|---|---:|
| Neutral | 2,879 |
| Positive | 1,363 |
| Negative | 604 |
| **Total** | **4,846** |

The notebook uses a 70/30 train-test split with `random_state=42`. The classical-model workflow uses TF-IDF features with a maximum of 5,000 features. The label mapping is negative = 0, neutral = 1, positive = 2.

Please check the dataset's original source and licence before redistributing it separately from this repository.

## Models and methods

### Classical machine-learning models

- **Logistic Regression** — TF-IDF features with grid search over regularisation and solver settings.
- **Support Vector Machine (SVM)** — TF-IDF features with grid search over kernel and regularisation settings.
- **Random Forest** — TF-IDF features with grid search over tree and feature-selection settings.

### Transformer-based approaches

- **BERT** — `bert-base-uncased` fine-tuned for three-class sequence classification.
- **FinBERT** — `ProsusAI/finbert` used through a sentiment-analysis pipeline.

The notebook contains the implementation and evaluation workflow. The reported figures below are the saved notebook outputs, not a fresh rerun.

## Results recorded in the notebook

The following scores are taken from the notebook's saved evaluation outputs. Precision, recall and F1-score are macro-averaged.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7600 | 0.7247 | 0.7170 | 0.7207 |
| SVM | 0.7586 | 0.7100 | 0.7249 | 0.7166 |
| Random Forest | 0.7428 | 0.7193 | 0.6473 | 0.6695 |
| Fine-tuned BERT | 0.8487 | 0.8238 | 0.8462 | 0.8343 |
| FinBERT | 0.8989 | 0.8744 | 0.9127 | 0.8916 |

**Best recorded macro F1-score:** FinBERT (0.8916) in the saved notebook run.

These values should be treated as the notebook's recorded experiment results. For a rigorous comparison, rerun all models using the same fixed train/validation/test protocol and document model-specific preprocessing, checkpoint details, and inference settings. In particular, FinBERT is used as a pretrained pipeline in this notebook, whereas BERT is fine-tuned on the training data.

## Visualisations and analysis

The notebook includes:

- Class distribution inspection
- Text preprocessing and financial-term normalisation
- Model training and hyperparameter search for classical baselines
- Confusion matrices
- A model-performance comparison chart
- A written discussion of the results

Open the notebook: [`notebook/Financial_Sentiment_Analysis.ipynb`](notebook/Financial_Sentiment_Analysis.ipynb).

## Repository structure

```text
Financial-Sentiment-Analysis/
├── Dataset/
│   └── all-data.csv
├── notebook/
│   └── Financial_Sentiment_Analysis.ipynb
├── Project_Proposal_Template.pdf
├── poster_nlp.pdf
├── Github link
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Tonmoy60/Financial-Sentiment-Analysis.git
cd Financial-Sentiment-Analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch installation can depend on your operating system and whether you plan to use a CUDA-enabled GPU. If the default installation does not match your hardware, follow the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).

### 4. Run the notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `notebook/Financial_Sentiment_Analysis.ipynb` and run the cells in order.

**Important reproducibility note:** The original notebook contains a machine-specific absolute dataset path in one cell. Before running it on another computer, change that path to the repository-relative path:

```python
df = pd.read_csv(
    "Dataset/all-data.csv",
    names=["Sentiment", "News Headline"],
    encoding="ISO-8859-1"
)
```

The notebook also includes installation commands and saved outputs from its original environment. Use the repository's `requirements.txt` for a clean environment rather than relying on those machine-specific installation cells.

## Limitations and next steps

- Use a single documented split and evaluation protocol for every model comparison.
- Add per-class precision, recall and F1-score to show performance on the under-represented negative class.
- Record the exact preprocessing and checkpoint configuration for each transformer.
- Remove machine-specific paths and environment-specific notebook output before presenting a clean reproducible run.
- Consider repeated runs or cross-validation for a more robust estimate of performance.
- Add a small prediction example showing how a new headline is classified.

## Project materials

- [Research notebook](notebook/Financial_Sentiment_Analysis.ipynb)
- [Project proposal](Project_Proposal_Template.pdf)
- [NLP poster](poster_nlp.pdf)

## Author

**Md Azim Khan** — [GitHub profile](https://github.com/Tonmoy60)

This repository is part of my machine-learning and NLP project portfolio.
