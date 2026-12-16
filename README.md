<div align="center">

# DocuMind AI

**Unsupervised document intelligence: find the structure inside a collection of documents**

Upload research papers or articles and DocuMind groups them into themes, maps how similar they are, extracts topics and summarises each cluster, using either lexical TF-IDF features or semantic SBERT embeddings.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/SBERT-all--MiniLM--L6--v2-blue)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
[![CI](https://github.com/KaavyaGala546/DocuMind-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/KaavyaGala546/DocuMind-AI/actions/workflows/ci.yml)

**[Live demo](https://docu-mind-ai-kaavya.streamlit.app/)** · [Full demo video](assets/screenshots/preview.mp4) · [Project report](report.tex)

<img src="docs/demo.gif" alt="DocuMind clustering a corpus: cluster insights, topic keywords and summaries" width="900">

<sub>The demo runs on Streamlit Community Cloud. If it has been idle, select "wake up" and allow about a minute.</sub>

</div>

---

## Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Lexical and semantic modes](#lexical-and-semantic-modes)
- [Results](#results)
- [Screenshots](#screenshots)
- [Getting started](#getting-started)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Team](#team)

## Overview

Given a set of unlabelled documents, DocuMind answers three questions without any training data: *which documents belong together, what is each group about, and how close is every document to every other one.*

| View | Output |
|---|---|
| **Clusters** | K-Means++ groups the documents, with *k* chosen automatically by a silhouette-score sweep. A 2-D PCA projection, cluster cards and keywords. |
| **Topics** | LDA topic modelling over the corpus. |
| **Similarity** | Cosine-similarity heatmap for every pair of documents. |
| **Document explorer** | Each document with its keywords highlighted, plus an extractive TextRank summary (PageRank over sentences). |

Input can be your own `.pdf` and `.txt` files or one of three bundled corpora: research PDFs, technical articles (quantum computing, cybersecurity, telemedicine) and a semantic-equivalence demo.

## Pipeline

```mermaid
flowchart TD
    IN["PDF / TXT upload<br/>or bundled corpus"] --> LOAD["utils.py<br/>text extraction"]
    LOAD --> PRE["preprocessing.py<br/>sanitise, POS-aware lemmatisation,<br/>stop-word removal (NLTK)"]
    PRE --> TFIDF["TF-IDF<br/>uni- and bigrams, sublinear tf"]
    LOAD --> SBERT["SBERT all-MiniLM-L6-v2<br/>chunked encoding of raw text"] --> PCA["PCA"]
    TFIDF -- "lexical mode" --> X["Feature matrix"]
    PCA -- "semantic mode" --> X
    X --> K["Silhouette sweep<br/>k = 2 .. 10"] --> KM["K-Means++ clustering"]
    X --> SIM["Cosine similarity"]
    TFIDF --> LDA["LDA topics"]
    LOAD --> TR["TextRank summaries"]
    KM --> APP["app.py<br/>Streamlit + Plotly dashboard"]
    LDA --> APP
    SIM --> APP
    TR --> APP
```

## Lexical and semantic modes

| | TF-IDF (lexical) | SBERT + PCA (semantic) |
|---|---|---|
| Represents | Word frequency | Meaning (`all-MiniLM-L6-v2`, chunk-encoded) |
| Strength | Interpretable keywords, fast, feeds LDA | Matches documents that say the same thing in different words |
| Weakness | Blind to synonyms and paraphrase | Less interpretable |

The **semantic-equivalence demo** makes the difference visible. Three reports describe the same shopping event in entirely different words. TF-IDF rates them as almost unrelated; SBERT groups them together.

## Results

From the [project report](report.tex):

| Corpus | Mode | Silhouette (k) | Cluster accuracy |
|---|---|---|---|
| Technical articles (9 docs) | **SBERT + PCA** | **0.990** (k=3) | 100% |
| Technical articles (9 docs) | TF-IDF | 0.153 (k=3) | 100% |
| Research PDFs (7 docs) | SBERT + PCA | 0.248 (k=2) | n/a |
| Research PDFs (7 docs) | TF-IDF | 0.071 (k=2) | n/a |

Both modes separate the three domains correctly, and semantic mode produces far tighter clusters (silhouette about 6.5 times higher). The corpora are small and deliberately domain-distinct, so these figures validate the pipeline rather than benchmark it.

## Screenshots

<table>
<tr>
<td width="33%"><img src="docs/at150.png" alt="Similarity heatmap"></td>
<td width="33%"><img src="docs/at190.png" alt="Cluster insights"></td>
<td width="33%"><img src="docs/at230.png" alt="Topic modelling"></td>
</tr>
<tr>
<td><sub><b>Similarity</b>: cosine matrix</sub></td>
<td><sub><b>Cluster insights</b>: keywords and summaries</sub></td>
<td><sub><b>Topics</b>: LDA themes</sub></td>
</tr>
</table>

## Getting started

```bash
git clone https://github.com/KaavyaGala546/DocuMind-AI.git
cd DocuMind-AI
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the SBERT model (about 90 MB). A dev-container configuration is included for GitHub Codespaces.

## Project structure

```
app.py               Streamlit dashboard
preprocessing.py     text cleaning and lemmatisation
modeling.py          vectorisation, clustering, topics, similarity, summarisation
utils.py             PDF and TXT loading
create_corpus.py     builds the bundled technical-article corpus
research_documents/  bundled corpora
report.tex           project report: method, evaluation, team
```

Every push is linted with Pylint in GitHub Actions.

## Limitations

- Summaries are extractive, not generated.
- LDA is unreliable on very small corpora.
- Evaluation uses small, curated corpora.

## Team

Built for the *Intro to GenAI* course. Contributions as recorded in the project report:

| Member | Contribution |
|---|---|
| Harshit Shakya | TF-IDF and SBERT pipelines, K-Means clustering, Streamlit UI, GitHub and CI/CD |
| Kunal Vats | Clustering research, silhouette analysis and validation, PCA visualisation testing, benchmarking |
| [Kaavya Gala](https://github.com/KaavyaGala546) | Literature review, corpus design and curation, exploratory data analysis, report |
| Swagato Bauri | NLP preprocessing research, TextRank summarisation testing, QA, documentation |
