# ProjectSim: Hybrid NLP Project Topic Similarity Detection
BIS586 Mini Project, Batch 17. Phase I prototype.

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The first run needs internet once: it downloads the SBERT model (about 90 MB) and NLTK data, then works offline.
If SBERT cannot load, the app falls back to an LSA stand-in and says so in the sidebar.

## Files
| File | Role |
|---|---|
| `app.py` | Streamlit UI: checker, how-it-works, evaluation, corpus and log |
| `engine.py` | Preprocessing, TF-IDF, SBERT, fusion, SQLite, metrics |
| `corpus.py` | 179 past titles (cleaned). See `CORPUS_CHANGES.md` |
| `eval_pairs.py` | 40 PLACEHOLDER labelled pairs. Replace with faculty labels |
| `projectsim.db` | Created on first run: titles, cached embeddings, submission log |

## Pipeline
Title, preprocess (expand abbreviations, stopwords, lemmatise), TF-IDF cosine (lexical) and
SBERT cosine (semantic), then S = α·S_sem + (1 − α)·S_lex, then top-k matches, shared terms and verdict.

## Before the final report
1. Get faculty to label 150+ pairs (CSV upload in the Evaluation tab: title_a, title_b, label).
2. Split the pairs into tune and test. Pick α and the bands on tune, report precision/recall/F1 on test.
3. Report TF-IDF only vs SBERT only vs hybrid.
