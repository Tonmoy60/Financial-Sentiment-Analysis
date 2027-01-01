# Financial Sentiment Analysis

An NLP project that classifies financial news headlines into **negative**, **neutral**, and **positive** sentiment. It compares TF-IDF-based classical machine-learning models with transformer-based approaches, including BERT and FinBERT.

## Project overview

Financial language is domain-specific: words about earnings, forecasts, margins, acquisitions, and market performance can carry meanings that differ from everyday language. This project explores how different modelling approaches classify short financial news headlines.

**Research questions**

- How well do classical ML models classify sentiment in financial headlines?
- Do transformer-based approaches improve on TF-IDF baselines?
- How do the models compare using accuracy and macro-averaged precision, recall, and F1-score?

## Dataset

The repository includes `Dataset/all-data.csv`, containing **4,846 labelled headlines** from the Financial PhraseBank-style Kaggle financial news dataset.

| Sentiment | Examples | Share |
|---|---:|---:|
| Neutral | 2,879 | 59.4% |
| Positive | 1,363 | 28.1% |
| Negative | 604 | 12.5% |
| **Total** | **4,846** | **100%** |

The notebook loads the file as two columns: sentiment and headline. Labels are encoded as negative = 0, neutral = 1, and positive = 2.

The recorded split uses 70% for training and 30% for testing with `random_state=42`. The classical models use a TF-IDF representation with a maximum of 5,000 features. BERT also uses a validation split within the training partition.

Please consult the original dataset source and its terms before redistributing the data independently.

## Workflow

1. Load and inspect the labelled headlines.
2. Normalize text, including selected financial expressions such as currency amounts, percentages, quarter labels, EBITDA, and ROI.
3. Encode the three sentiment classes and create the train/test split.
4. Fit TF-IDF features on the training data.
5. Train and tune classical baselines using five-fold grid search with macro F1 as the search score.
6. Fine-tune `bert-base-uncased` for three-class classification using class-weighted loss.
7. Run the pretrained `ProsusAI/finbert` sentiment pipeline.
8. Evaluate each model and compare the recorded results and confusion matrices.

## Models

| Model | Approach |
|---|---|
| Logistic Regression | TF-IDF features, class weighting, five-fold grid search |
| Support Vector Machine | TF-IDF features, class weighting, five-fold grid search |
| Random Forest | TF-IDF features, class weighting, five-fold grid search |
| Fine-tuned BERT | `bert-base-uncased`, three output classes, class-weighted loss |
| FinBERT | Pretrained `ProsusAI/finbert` sentiment-analysis pipeline |

## Recorded results

The table below reproduces the saved comparison table in the notebook. Precision, recall, and F1 are macro-averaged.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7600 | 0.7247 | 0.7170 | 0.7207 |
| SVM | 0.7586 | 0.7100 | 0.7249 | 0.7166 |
| Random Forest | 0.7428 | 0.7193 | 0.6473 | 0.6695 |
| Fine-tuned BERT | 0.8487 | 0.8238 | 0.8462 | 0.8343 |
| FinBERT | **0.8989** | **0.8744** | **0.9127** | **0.8916** |

**Best recorded macro F1:** FinBERT, 0.8916.

These are saved notebook results, not a fresh run performed for this README update. The notebook's later prose discussion contains a few numerical statements that do not match the comparison table (notably the Random Forest and fine-tuned BERT F1 values); the table above is used consistently here because it is generated directly from the notebook's metric variables.

### Model performance

![Saved comparison chart for accuracy, macro precision, macro recall, and macro F1](docs/images/model-performance-comparison.png)

### Confusion matrices

The matrices below show the saved test-set predictions for each model. Rows are actual labels and columns are predicted labels.

![Saved confusion matrices for the five sentiment models](docs/images/confusion-matrices.png)

## Interpretation

- The transformer approaches have higher recorded macro F1 than the classical TF-IDF baselines in this experiment.
- FinBERT has the strongest recorded scores in the comparison table.
- The negative class is the smallest class in the dataset, so accuracy alone is not sufficient; macro-averaged metrics and per-class confusion patterns are important.
- These results should not be treated as a definitive benchmark. FinBERT is used as a pretrained inference pipeline, while BERT is fine-tuned on the training partition. Their training and adaptation procedures are therefore different.

## Repository structure

```text
Financial-Sentiment-Analysis/
├── Dataset/
│   └── all-data.csv
├── notebook/
│   └── Financial_Sentiment_Analysis.ipynb
├── docs/
│   └── images/
│       ├── confusion-matrices.png
│       └── model-performance-comparison.png
├── Project_Proposal_Template.pdf
├── poster_nlp.pdf
├── requirements.txt
├── Github link
└── README.md
```

## Getting started

### Requirements

- Python 3.10+ recommended
- Git
- Jupyter Notebook
- PyTorch and Transformers

The repository's `requirements.txt` lists the Python packages used by the notebook. PyTorch installation can vary by operating system and GPU/CUDA setup; use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) when needed.

### Clone the repository

```bash
git clone https://github.com/Tonmoy60/Financial-Sentiment-Analysis.git
cd Financial-Sentiment-Analysis
```

### Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the notebook

```bash
jupyter notebook
```

Open `notebook/Financial_Sentiment_Analysis.ipynb` and run the cells in order.

**Before running:** The original notebook contains a machine-specific absolute dataset path. Replace it with a repository-relative path such as:

```python
df = pd.read_csv(
    "Dataset/all-data.csv",
    names=["Sentiment", "News Headline"],
    encoding="ISO-8859-1"
)
```

The notebook also contains installation commands from its original environment. Prefer installing packages in the virtual environment before starting Jupyter.

## Limitations and future improvements

- Standardize the evaluation protocol and report the exact preprocessing and model configuration for every approach.
- Add per-class precision, recall, and F1 to make performance on the under-represented negative class explicit.
- Record transformer checkpoint revisions and inference settings for reproducibility.
- Correct the inconsistent numerical commentary in the notebook so its prose agrees with its metric table and confusion matrices.
- Remove environment-specific paths and notebook installation cells from a clean reproducibility pass.
- Consider repeated runs or cross-validation to estimate result variability.
- Add a small, reproducible prediction example for a new headline.

## Project materials

- [Research notebook](notebook/Financial_Sentiment_Analysis.ipynb)
- [Project proposal](Project_Proposal_Template.pdf)
- [NLP poster](poster_nlp.pdf)

## Author

**Md Azim Khan** | [GitHub profile](https://github.com/Tonmoy60)

This repository is part of my machine-learning and NLP project portfolio.
