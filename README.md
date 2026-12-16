<div align="center">

# DocuMind AI

**Find the structure inside a pile of documents.**
Upload research papers or articles, and DocuMind groups them into themes, maps how similar they are, pulls out topics, and summarises each cluster. It works in two modes: classical **TF-IDF** and semantic **SBERT** embeddings.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/SBERT-all--MiniLM--L6--v2-blue)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
[![CI](https://github.com/KaavyaGala546/DocuMind-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/KaavyaGala546/DocuMind-AI/actions/workflows/ci.yml)

**[Live demo](https://docu-mind-ai-kaavya.streamlit.app/)** · [Full demo video](assets/screenshots/preview.mp4) · [Project report](report.tex)

<img src="docs/demo.gif" alt="DocuMind clustering a corpus: cluster insights, topic keywords and summaries" width="900">

<sub>The demo runs on Streamlit Community Cloud. If it has been idle, click "wake up" and give it a minute.</sub>

</div>

---

## What it does

| Tab | Output |
|---|---|
| **Clusters** | K-Means++ groups documents, with *k* picked automatically by a silhouette-score sweep. Includes a 2-D PCA scatter, cluster cards and keywords. |
| **Topics** | LDA topic modelling over the corpus. |
| **Similarity** | A cosine-similarity heatmap across every pair of documents. |
| **Document Explorer** | Each document with its keywords highlighted, plus an extractive **TextRank** summary (PageRank over sentences). |

Sources: your own `.pdf` / `.txt` uploads, or three bundled corpora: research PDFs, technical articles (quantum computing, cybersecurity, telemedicine), and a *semantic equivalence* demo.

## Why two modes

| | TF-IDF (lexical) | SBERT + PCA (semantic) |
|---|---|---|
| Represents | Word frequency (bigrams, sublinear tf) | Meaning (`all-MiniLM-L6-v2`, chunk-encoded) |
| Strength | Interpretable keywords, fast, feeds LDA | Matches documents that say the same thing in different words |
| Weakness | Blind to synonyms | Less interpretable |

The **semantic equivalence demo** makes the difference visible. Three reports describe the same shopping event in completely different words. TF-IDF scores them as about 0 similar, and SBERT matches them.

## Results

From the [project report](report.tex):

| Corpus | Mode | Silhouette (k) | Cluster accuracy |
|---|---|---|---|
| Technical articles (9 docs) | **SBERT + PCA** | **0.990** (k=3) | 100% |
| Technical articles (9 docs) | TF-IDF | 0.153 (k=3) | 100% |
| Research PDFs (7 docs) | SBERT + PCA | 0.248 (k=2) | n/a |
| Research PDFs (7 docs) | TF-IDF | 0.071 (k=2) | n/a |

Both modes separate the three domains correctly. Semantic mode gives far cleaner clusters (silhouette about 6.5× higher). The corpora are small and were written to be domain-distinct, so read these as a validation of the pipeline, not a benchmark.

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

## Pipeline

```
 PDF / TXT ──► preprocessing.py   sanitise, POS-aware lemmatise, stop-words (NLTK)
                  │
          ┌───────┴────────┐
          ▼                ▼
     TF-IDF           SBERT embeddings ─► PCA
          └───────┬────────┘
                  ▼
           modeling.py      K-Means++ (silhouette sweep for k), LDA, cosine similarity, TextRank
                  ▼
             app.py         Streamlit + Plotly dashboard
```

## Run it locally

```bash
git clone https://github.com/KaavyaGala546/DocuMind-AI.git
cd DocuMind-AI
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the SBERT model (about 90 MB). A dev container config is included for Codespaces.

## Project structure

```
app.py               Streamlit dashboard
preprocessing.py     text cleaning and lemmatisation
modeling.py          vectorisation, clustering, topics, similarity, summarisation
utils.py             file loading (PDF / TXT)
create_corpus.py     builds the bundled technical-article corpus
research_documents/  bundled corpora
report.tex           project report (method, evaluation, team)
```

Every push is linted with Pylint in GitHub Actions.

## Limitations

- Summaries are extractive, not generated.
- LDA is weak on very small corpora.
- Evaluation uses small, curated corpora.

## Team

Built for the *Intro to GenAI* course. Roles as listed in the project report:

| Member | Contribution |
|---|---|
| Harshit Shakya | TF-IDF and SBERT pipelines, K-Means clustering, Streamlit UI, GitHub and CI/CD |
| Kunal Vats | Clustering research, silhouette analysis and validation, PCA visualisation testing, benchmarking |
| [Kaavya Gala](https://github.com/KaavyaGala546) | Literature review, corpus design and curation, exploratory data analysis, report |
| Swagato Bauri | NLP preprocessing research, TextRank summarisation testing, QA, documentation |
