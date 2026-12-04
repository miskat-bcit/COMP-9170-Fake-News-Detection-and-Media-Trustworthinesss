# Fake News Detection and Media Trustworthiness
A Comparative Study of Explainable Machine Learning Models and Credibility Scoring

**BCIT | COMP 9170 – Data Science | Group 6 | Miskat Jahan and Radhika**

## Overview
We compare TF-IDF Multinomial Naive Bayes (NB), Logistic Regression (LR), and fine-tuned DistilBERT on the Kaggle Fake and Real News Dataset. We examine duplicate leakage, topic generalization, source sensitivity, explainability and probability calibration. Macro F1 is the primary metric.

## Research questions
1. How well do the models distinguish the dataset labels?
2. How does performance change on a held-out topic and when source cues are removed?
3. What features influence predictions?
4. Can calibrated probabilities provide a useful, limited article-level indicator?

## Experimental design
44,898 original articles; 38,368 after cleaning; 38,256 related-article groups. Group-disjoint partitions: training 18,804; validation 3,135; calibration 3,134; internal test 6,271; held-out international affairs 7,021. Three related non-topic articles were excluded. Seed 42. Baselines use full text; DistilBERT uses up to 256 tokens and two epochs.

## Results
Macro F1 (%) from the saved experiment:

| Condition | NB | LR | DistilBERT |
|---|---:|---:|---:|
| Internal original | 93.57 | 98.61 | 100.00 |
| Held-out original | 90.99 | 97.71 | 100.00 |
| Internal masked | 93.17 | 97.29 | 78.31 |
| Internal stripped retraining | 93.08 | 97.78 | 99.79 |
| Held-out stripped retraining | 90.51 | 96.56 | 98.96 |

![Model comparison](figures/summary/macro_f1_all_conditions.png)

## Repository structure
- `notebooks/`: executed end-to-end notebook
- `data/`: dataset instructions
- `results/`: metrics, predictions, preprocessing, training and explanation records
- `figures/`: confusion matrices, reliability diagrams and summary charts
- `paper/`: final PDF and LaTeX source
- `presentation/`: final slides
- `scripts/`: summary plotting script

## Team contributions
| Member | Research responsibilities | Upload responsibilities |
|---|---|---|
| Miskat Jahan | Dataset collection and exploration; NB and LR implementation; Colab experiments; calibration and credibility scoring | Notebook, training and prediction outputs, calibration plots, paper, presentation, repository documentation and plotting script |
| Radhika | Preprocessing, duplicate detection, generalization testing, source bias analysis and interpretation | Dataset instructions, cleaning/topic/partition/source CSVs, influential words and error examples, confusion matrices and source sensitivity plots |

Both contributed to topic selection, research questions, proposal, literature review, DistilBERT, paper and presentation. Upload ownership does not imply sole authorship.

## Project timeline (2026)
| Dates | Milestone | Deliverable |
|---|---|---|
| Nov 9–12 | Research planning | Proposal |
| Nov 13–20 | Literature and methodology | Background and experimental design |
| Nov 21–28 | Model development | Three classifiers and preprocessing |
| Nov 29 | Final experiments | Metrics and visualizations |
| Nov 30–Dec 1 | Paper preparation | Canadian AI Conference paper |
| Dec 1–2 | Presentation preparation | Slides and rehearsal |
| Dec 3 | Final submission (scheduled) | Paper and supporting materials |

## Reproducing the results
### Full experiment
1. Download Fake.csv and True.csv from https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset (see `data/README.md`).
2. Open `notebooks/Group6_Final_Fake_News_Experiment.ipynb` in Google Colab and enable a GPU.
3. Run cells in order and upload both CSVs when prompted. The notebook installs datasketch 1.6.5, transformers 4.48.3 and accelerate 1.3.0; see `requirements.txt` for remaining dependencies.
4. The final cell creates `final_results.zip`. Download it from the Colab Files panel if automatic download fails.
5. To check colab file ## Run the Notebook in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/miskat-bcit/COMP-9170-Fake-News-Detection-and-Media-Trustworthinesss/blob/main/notebooks/Group6_Final_Fake_News_Experiment.ipynb)

### Regenerate summary figures without retraining
From the repository root:
```bash
python -m pip install pandas matplotlib
python scripts/plot_summary.py
```
The script reads the saved results and writes summary figures. The original experiment CSVs and plots come from the recovered Colab archive; confusion counts and summary charts were derived from saved outputs. No retraining was performed for packaging. Exact versions of some libraries and hardware were not recorded, so exact replication is not guaranteed.

## Limitations
One previously explored corpus, one held-out proxy topic, one training seed, approximate duplicate detection and no independent external factual verification. Credibility is 100 times calibrated probability of dataset real-class membership, not factual truth or publisher trustworthiness. Review dataset redistribution terms before making the repository public; example CSVs contain article excerpts.

## AI usage
ChatGPT was used for general clarification while learning how some algorithms work, and for guidance on LaTeX formatting. Grammarly was used to check for grammatical errors. AI was not used to produce the analysis, interpretation, or conclusions. All implementation, code, and writing were done by us.
