"""ProjectSim engine: preprocessing, TF-IDF + SBERT scoring, fusion, storage, metrics."""
from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DB_PATH = Path(__file__).parent / "projectsim.db"
SBERT_NAME = "all-MiniLM-L6-v2"

# --------------------------------------------------------------------------
# 1. Preprocessing  (clean -> tokenise -> stopwords -> lemmatise)
# --------------------------------------------------------------------------
# Abbreviations / spelling variants expanded BEFORE tokenising, so "ML" and
# "Machine Learning" produce the same terms.
_ABBR = [
    (r"\bml\b", "machine learning"),
    (r"\bdl\b", "deep learning"),
    (r"\bmla\b", "machine learning algorithm"),
    (r"\bcnns?\b", "convolutional neural network"),
    (r"\bnlp\b", "natural language processing"),
    (r"\bai\b", "artificial intelligence"),
    (r"\biot\b", "internet of things"),
    (r"\bblock\s*chain\b", "blockchain"),
    (r"\bdeep\s*fake\b", "deepfake"),
    (r"\bdecentrali[sz]ed\b", "decentralized"),
    (r"\bfake\b", "fake"),
    (r"\btumou?rs?\b", "tumor"),
    (r"\brecogni[sz]e\b", "recognize"),
]

# Generic words that appear in almost every title. Removing them stops them
# from creating false similarity ("down-weight generic words").
DOMAIN_STOP = {
    "use", "using", "base", "based", "system", "application", "approach",
    "technique", "technology", "platform", "software", "efficient", "novel",
    "intelligent", "app", "website", "web",
}

# Light derivational normalisation so detect/detection etc. match.
_DERIV = {
    "detection": "detect", "prediction": "predict", "classification": "classify",
    "recognition": "recognize", "identification": "identify", "segmentation": "segment",
    "estimation": "estimate", "evaluation": "evaluate", "translation": "translate",
    "summarizer": "summarize", "generation": "generate", "forecasting": "forecast",
    "recommendation": "recommend", "diagnosis": "diagnose", "monitoring": "monitor",
    "analysing": "analyze", "analysis": "analyze", "analyse": "analyze",
    "recognise": "recognize", "voting": "vote", "grading": "grade", "checking": "check", "marking": "mark",
}

_STOP: set[str] = set()
_LEMMA = None


def _init_nlp() -> None:
    """Load NLTK stopwords + WordNet lemmatiser (downloads once on first run)."""
    global _STOP, _LEMMA
    if _LEMMA is not None:
        return
    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        try:
            _STOP = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            _STOP = set(stopwords.words("english"))
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lem.lemmatize("tests")
        _LEMMA = lem
    except Exception:  # offline fallback: tiny stopword list + suffix rules
        _STOP = {"a", "an", "the", "of", "for", "and", "in", "on", "to", "with", "from", "by", "at", "over", "is"}
        _LEMMA = False


def _lemma(w: str) -> str:
    if _LEMMA:
        return _LEMMA.lemmatize(_LEMMA.lemmatize(w, "v"), "n")
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + rep
    return w


def expand(text: str) -> str:
    """Expand abbreviations (kept readable, original word order preserved)."""
    t = text
    for pat, rep in _ABBR:
        t = re.sub(pat, rep, t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def preprocess(text: str) -> list[str]:
    """Clean -> tokenise -> remove stopwords -> lemmatise. Returns a list of lemmas."""
    _init_nlp()
    t = expand(text).lower()
    out = []
    for w in re.findall(r"[a-z][a-z0-9]+", t):
        if w in _STOP or w in DOMAIN_STOP:
            continue
        lw = _lemma(w)
        lw = _DERIV.get(lw, lw)
        if lw in _STOP or lw in DOMAIN_STOP or len(lw) < 2:
            continue
        out.append(lw)
    return out


# --------------------------------------------------------------------------
# 2. Storage (SQLite)
# --------------------------------------------------------------------------
def _db(path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS projects (id INTEGER PRIMARY KEY, year TEXT, title TEXT);
        CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, model TEXT, vec BLOB);
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, title TEXT, abstract TEXT,
            alpha REAL, closest TEXT, score REAL, verdict TEXT);
        """
    )
    return con


def log_submission(title, abstract, alpha, closest, score, verdict) -> None:
    con = _db()
    con.execute(
        "INSERT INTO submissions (ts,title,abstract,alpha,closest,score,verdict) VALUES (?,?,?,?,?,?,?)",
        (time.strftime("%Y-%m-%d %H:%M:%S"), title, abstract, alpha, closest, float(score), verdict),
    )
    con.commit()
    con.close()


def read_log(limit: int = 50):
    con = _db()
    rows = con.execute(
        "SELECT ts,title,closest,score,verdict FROM submissions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    con.close()
    return rows


# --------------------------------------------------------------------------
# 3. Engine
# --------------------------------------------------------------------------
@dataclass
class Match:
    idx: int
    year: str
    title: str
    hybrid: float
    semantic: float
    lexical: float
    shared: list[str] = field(default_factory=list)


def verdict_for(score: float, t_review: float, t_similar: float) -> tuple[str, str]:
    if score >= t_similar:
        return "Similar", "Reject"
    if score >= t_review:
        return "Needs Review", "Modify"
    return "Not Similar", "Accept"


class SimilarityEngine:
    def __init__(self, records: list[dict], use_sbert: bool = True):
        _init_nlp()
        self.records = records
        self.titles = [r["title"] for r in records]
        self.tokens = [preprocess(t) for t in self.titles]
        self.docs = [" ".join(t) for t in self.tokens]

        # Lexical side: TF-IDF over unigrams + bigrams of the lemmatised titles
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"\S+", lowercase=False)
        self.X = self.tfidf.fit_transform(self.docs)

        # Semantic side: SBERT (preferred) or LSA stand-in if the model is unavailable
        self.backend, self.backend_note, self._model, self._svd = "lsa", "", None, None
        self._init_semantic(use_sbert)

        # Sync titles into SQLite (storage layer)
        con = _db()
        con.executemany(
            "INSERT OR REPLACE INTO projects (id,year,title) VALUES (?,?,?)",
            [(r["id"], r["year"], r["title"]) for r in records],
        )
        con.commit()
        con.close()

    # ---- semantic backend --------------------------------------------------
    def _init_semantic(self, use_sbert: bool) -> None:
        if use_sbert:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(SBERT_NAME)
                self.E = self._cached_embeddings()
                self.backend = "sbert"
                self.backend_note = f"SBERT ({SBERT_NAME}, 384-dim)"
                return
            except Exception as e:  # missing package, no internet on first run, etc.
                self.backend_note = f"SBERT unavailable ({type(e).__name__}); using LSA stand-in"
        else:
            self.backend_note = "LSA stand-in selected"
        n_comp = max(2, min(60, self.X.shape[1] - 1, self.X.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=0)
        self.E = normalize(self._svd.fit_transform(self.X))

    def _cached_embeddings(self) -> np.ndarray:
        """Embeddings are computed once and cached in SQLite."""
        con = _db()
        keys = [hashlib.md5(f"{SBERT_NAME}|{expand(t)}".encode()).hexdigest() for t in self.titles]
        cached = {k: np.frombuffer(v, dtype=np.float32) for k, v in con.execute(
            "SELECT key, vec FROM embeddings WHERE model=?", (SBERT_NAME,))}
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            vecs = self._model.encode([expand(self.titles[i]) for i in missing],
                                      normalize_embeddings=True, show_progress_bar=False)
            for i, v in zip(missing, vecs):
                v = np.asarray(v, dtype=np.float32)
                cached[keys[i]] = v
                con.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?)", (keys[i], SBERT_NAME, v.tobytes()))
            con.commit()
        con.close()
        return np.vstack([cached[k] for k in keys])

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "sbert":
            return np.asarray(self._model.encode([expand(t) for t in texts],
                                                 normalize_embeddings=True, show_progress_bar=False))
        q = self.tfidf.transform([" ".join(preprocess(t)) for t in texts])
        return normalize(self._svd.transform(q))

    # ---- scoring -------------------------------------------------------------
    def _lex(self, texts: list[str]) -> np.ndarray:
        q = self.tfidf.transform([" ".join(preprocess(t)) for t in texts])
        return (q @ self.X.T).toarray()  # rows are L2-normalised -> dot product = cosine

    def _sem(self, texts: list[str]) -> np.ndarray:
        return np.clip(self.encode(texts) @ self.E.T, 0, 1)

    def search(self, title: str, abstract: str = "", alpha: float = 0.65,
               top_k: int = 5, abstract_weight: float = 0.25) -> list[Match]:
        texts = [title] + ([abstract] if abstract.strip() else [])
        lex, sem = self._lex(texts), self._sem(texts)
        if len(texts) == 2:  # abstract only nudges the score; the corpus holds titles only
            lex = (1 - abstract_weight) * lex[0] + abstract_weight * lex[1]
            sem = (1 - abstract_weight) * sem[0] + abstract_weight * sem[1]
        else:
            lex, sem = lex[0], sem[0]
        hybrid = alpha * sem + (1 - alpha) * lex
        qtok = preprocess(title)
        vocab, idf = self.tfidf.vocabulary_, self.tfidf.idf_
        out = []
        for i in np.argsort(-hybrid)[:top_k]:
            common = sorted(set(qtok) & set(self.tokens[i]), key=lambda w: -(idf[vocab[w]] if w in vocab else 0))
            r = self.records[i]
            out.append(Match(int(i), r["year"], r["title"], float(hybrid[i]), float(sem[i]), float(lex[i]), common))
        return out

    def explain(self, title: str) -> dict:
        """Intermediate values for the 'How it works' tab."""
        toks = preprocess(title)
        row = self.tfidf.transform([" ".join(toks)])
        inv = {v: k for k, v in self.tfidf.vocabulary_.items()}
        weights = sorted(((inv[j], float(row[0, j])) for j in row.nonzero()[1]), key=lambda x: -x[1])
        return {"expanded": expand(title), "tokens": toks, "weights": weights,
                "dim": int(self.E.shape[1]), "backend": self.backend}

    def pair_scores(self, pairs: list[tuple[str, str, int]]):
        A, B = [p[0] for p in pairs], [p[1] for p in pairs]
        qa = self.tfidf.transform([" ".join(preprocess(t)) for t in A])
        qb = self.tfidf.transform([" ".join(preprocess(t)) for t in B])
        lex = np.asarray(qa.multiply(qb).sum(axis=1)).ravel()
        sem = np.clip(np.sum(self.encode(A) * self.encode(B), axis=1), 0, 1)
        return lex, sem


# --------------------------------------------------------------------------
# 4. Evaluation helpers
# --------------------------------------------------------------------------
def prf(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def best_threshold(scores: np.ndarray, y: np.ndarray) -> dict:
    """Threshold on the score that maximises F1 (ties -> higher threshold)."""
    best = {"t": 0.5, "p": 0.0, "r": 0.0, "f1": -1.0}
    for t in np.unique(np.round(scores, 4)):
        p, r, f = prf(y, (scores >= t).astype(int))
        if f >= best["f1"]:
            best = {"t": float(t), "p": p, "r": r, "f1": f}
    return best


def calibrated_bands(scores: np.ndarray, y: np.ndarray, min_recall: float = 0.95) -> tuple[float, float]:
    """(needs_review_threshold, similar_threshold).

    Similar = best-F1 threshold. Needs Review = the highest threshold that still
    catches >= min_recall of true repeats, so a human sees almost every repeat.
    """
    t_sim = best_threshold(scores, y)["t"]
    t_rev = float(scores.min())
    for t in sorted(np.unique(np.round(scores, 4)), reverse=True):
        if t <= t_sim and prf(y, (scores >= t).astype(int))[1] >= min_recall:
            t_rev = float(t)
            break
    return min(t_rev, t_sim), t_sim


def alpha_sweep(lex: np.ndarray, sem: np.ndarray, y: np.ndarray, step: float = 0.05) -> list[dict]:
    rows = []
    for a in np.arange(0, 1 + 1e-9, step):
        s = a * sem + (1 - a) * lex
        b = best_threshold(s, y)
        rows.append({"alpha": round(float(a), 2), **b})
    return rows
