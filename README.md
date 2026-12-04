# Fake News Detection and Media Trustworthiness

**Course:** COMP 9170 – Data Science  
**Institution:** British Columbia Institute of Technology (BCIT)  
**Group:** 6  
**Team Members:** Miskat Jahan and Radhika

## Project Overview

This project compares three machine learning models for fake news detection and investigates their performance, generalization, source bias, and probability calibration.

## Models

- Multinomial Naive Bayes with TF-IDF
- Logistic Regression with TF-IDF
- DistilBERT

## Methodology

- Data cleaning and duplicate removal
- Near-duplicate detection using MinHash
- Group-disjoint data splitting
- Held-out topic evaluation
- Source bias analysis
- Probability calibration
- Model explainability and credibility scoring

## Key Results

| Model | Internal Macro F1 | Held-out Topic Macro F1 |
|---|---:|---:|
| Naive Bayes | 93.57% | 90.99% |
| Logistic Regression | 98.61% | 97.71% |
| DistilBERT | 100% | 100% |

The results also show that source-related information can strongly influence model performance.

## How to Run

1. Clone this repository.
2. Download the original dataset using the link provided in the data folder.
3. Install the required Python libraries.
4. Open the final Jupyter Notebook in Google Colab.
5. Enable GPU acceleration for DistilBERT.
6. Run the notebook cells in order.

## Limitations

The experiments are based on a single dataset. The credibility score represents the model's estimated probability of belonging to the dataset's real-news class, not verified factual accuracy.

## Project Deliverables

The final research paper, presentation, experimental results, and figures are included in this repository.
