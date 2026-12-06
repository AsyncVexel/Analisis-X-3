"""
Twitter/X Sentiment Analyzer
============================
An interactive Streamlit application for batch or real-time sentiment analysis
of social media data (Twitter/X), with model switching, rich visualizations,
and an optional geographic (digital map) view.

Features
--------
- Three input modes:
    1. Twitter/X API (Tweepy v2 recent search; batch, near-real-time polling)
    2. CSV upload (any file with a text column; supports many common schemas)
    3. Built-in sample dataset (for demo/testing without API access)
- Switchable AI sentiment models:
    * VADER          -> rule-based lexicon (fast, social-media tuned)
    * TextBlob       -> rule-based lexicon (simple, general purpose)
    * Transformers   -> ML-based (Hugging Face, twitter-roberta-base-sentiment)
    * Scikit-learn   -> ML-based (TF-IDF + Logistic Regression, trains on your
                        labeled CSV if it has a label column)
- Visualizations (Plotly + WordCloud):
    * Sentiment distribution (pie + bar)
    * Time-series trend of average sentiment score
    * Word clouds per sentiment class
    * Top hashtags / top mentioned users
    * Folium digital map of sentiment by geographic coordinates
- Performance:
    * st.cache_resource for heavy model loading and sklearn training
    * Batched transformer inference with GPU auto-detection
    * Vectorized preprocessing with precompiled regular expressions
- Robust error handling:
    * Twitter API rate limits, auth failures, network errors
    * CSV schema validation and encoding fallbacks
    * Graceful degradation when optional libraries are missing

Requirements
------------
    pip install streamlit pandas numpy plotly wordcloud folium streamlit-folium
    pip install vaderSentiment textblob scikit-learn tweepy
    pip install torch transformers  # only needed for the Transformers model

Optional for Twitter/X API access (set as Streamlit secrets or env vars):
    TWITTER_BEARER_TOKEN=xxxxx
    TWITTER_API_KEY=xxxxx
    TWITTER_API_SECRET=xxxxx
    TWITTER_ACCESS_TOKEN=xxxxx
    TWITTER_ACCESS_SECRET=xxxxx

Run:
    streamlit run twitter_sentiment_app.py

Author: Interactive Data Applications / AI Integration project
"""

from __future__ import annotations

import io
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Optional dependencies: import lazily and flag availability so the app still
# runs when a subset of libraries is installed.
# ----------------------------------------------------------------------------
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:  # pragma: no cover
    VADER_AVAILABLE = False

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:  # pragma: no cover
    TEXTBLOB_AVAILABLE = False

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:  # pragma: no cover
    WORDCLOUD_AVAILABLE = False

try:
    import tweepy
    TWEEPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    TWEEPY_AVAILABLE = False

try:
    import folium
    from folium.plugins import FastMarkerCluster
    from streamlit_folium import st_folium
    FOLIUM_AVAILABLE = True
except ImportError:  # pragma: no cover
    FOLIUM_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("twitter-sentiment-app")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SENTIMENT_COLORS = {
    "positive": "#2ecc71",
    "neutral": "#95a5a6",
    "negative": "#e74c3c",
}

# Common column names recognized as "the tweet text" in uploaded CSVs.
TEXT_COLUMN_CANDIDATES = ["text", "tweet", "content", "full_text", "body", "message"]
# Common column names recognized as the timestamp column.
DATE_COLUMN_CANDIDATES = ["created_at", "date", "timestamp", "time", "datetime", "tweet_created"]
# Common columns recognized as coordinates.
LAT_COLUMN_CANDIDATES = ["latitude", "lat", "y"]
LON_COLUMN_CANDIDATES = ["longitude", "lon", "lng", "long", "x"]

MODEL_VADER = "VADER (rule-based)"
MODEL_TEXTBLOB = "TextBlob (rule-based)"
MODEL_TRANSFORMER = "Transformer (ML, Hugging Face)"
MODEL_SKLEARN = "Scikit-learn (ML, TF-IDF + Logistic Regression)"

TWEETS_PER_REQUEST = 100  # Tweepy v2 max_results per request (10..100)


# ----------------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------------
@dataclass
class ApiCredentials:
    """Holder for Twitter/X API credentials resolved from secrets or env."""
    bearer_token: Optional[str] = None
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    access_token: Optional[str] = None
    access_secret: Optional[str] = None


# ----------------------------------------------------------------------------
# Credentials & Twitter API access (Tweepy v2)
# ----------------------------------------------------------------------------
def load_credentials() -> ApiCredentials:
    """Read Twitter credentials from Streamlit secrets, env vars, or sidebar."""
    def _get(key: str) -> Optional[str]:
        # Streamlit secrets take priority, then environment variables.
        try:
            if key in st.secrets:
                return str(st.secrets[key])
        except Exception:  # st.secrets may be unavailable locally
            pass
        return os.environ.get(key)

    return ApiCredentials(
        bearer_token=_get("TWITTER_BEARER_TOKEN"),
        api_key=_get("TWITTER_API_KEY"),
        api_secret=_get("TWITTER_API_SECRET"),
        access_token=_get("TWITTER_ACCESS_TOKEN"),
        access_secret=_get("TWITTER_ACCESS_SECRET"),
    )


def fetch_tweets_twitter_api(
    query: str,
    max_tweets: int = 200,
    creds: Optional[ApiCredentials] = None,
) -> pd.DataFrame:
    """
    Fetch recent tweets from the Twitter/X API v2 using Tweepy.

    Handles:
        - Missing/invalid credentials (401/403)
        - Rate limits (429): surfaces wait time in the error message
        - Bad queries (400): surfaces Twitter's validation message
        - Network errors and empty results

    Returns a DataFrame with columns: text, created_at, latitude, longitude.
    Raises RuntimeError with a user-friendly message on failure.
    """
    if not TWEEPY_AVAILABLE:
        raise RuntimeError("tweepy is not installed. Run: pip install tweepy")

    creds = creds or load_credentials()
    if not creds.bearer_token:
        raise RuntimeError(
            "No Twitter bearer token found. Add TWITTER_BEARER_TOKEN to "
            "Streamlit secrets or environment variables."
        )

    try:
        client = tweepy.Client(bearer_token=creds.bearer_token, wait_on_rate_limit=False)
        collected: list[dict] = []
        next_token: Optional[str] = None

        while len(collected) < max_tweets:
            per_request = min(TWEETS_PER_REQUEST, max_tweets - len(collected))
            response = client.search_recent_tweets(
                query=query,
                max_results=max(10, per_request),
                tweet_fields=["created_at", "geo", "lang"],
                expansions=["geo.place_id"],
                place_fields=["country", "full_name"],
                next_token=next_token,
            )

            data = response.data or []
            for tweet in data:
                lat = lon = None
                # Simple tweet-level geotag when available.
                geo = (tweet.geo or {}).get("coordinates") if tweet.geo else None
                if geo and "coordinates" in geo:
                    lon, lat = geo["coordinates"]
                collected.append(
                    {
                        "text": tweet.text,
                        "created_at": tweet.created_at,
                        "latitude": lat,
                        "longitude": lon,
                    }
                )

            next_token = response.meta.get("next_token") if response.meta else None
            if not data or not next_token:
                break

        if not collected:
            raise RuntimeError("No tweets found for that query in the last 7 days.")

        df = pd.DataFrame(collected)
        logger.info("Fetched %d tweets for query %r", len(df), query)
        return df

    except tweepy.TooManyRequests as exc:
        # Rate limited (HTTP 429): tell the user how long to wait if known.
        reset = getattr(getattr(exc, "response", None), "headers", {}).get("x-rate-limit-reset")
        wait = f" Try again after {datetime.fromtimestamp(int(reset), tz=timezone.utc):%H:%M UTC}." if reset else ""
        raise RuntimeError(f"Twitter API rate limit reached.{wait} Consider using CSV or sample data.") from exc
    except tweepy.Unauthorized as exc:
        raise RuntimeError("Twitter authentication failed (401). Check your bearer token.") from exc
    except tweepy.Forbidden as exc:
        raise RuntimeError("Access forbidden (403). Your API tier may not allow this endpoint.") from exc
    except tweepy.BadRequest as exc:
        raise RuntimeError(f"Twitter rejected the query (400): {exc}") from exc
    except tweepy.TweepyException as exc:
        raise RuntimeError(f"Twitter API error: {exc}") from exc
    except Exception as exc:  # network problems etc.
        raise RuntimeError(f"Unexpected error while fetching tweets: {exc}") from exc


# ----------------------------------------------------------------------------
# Sample data (offline demo)
# ----------------------------------------------------------------------------
_SAMPLE_TWEETS = [
    ("I absolutely LOVE the new update, best release this year! #amazing", 0),
    ("Worst customer service ever. Still waiting after 3 days. #fail", -1),
    ("Just tried the app. It's fine I guess, nothing special.", 0),
    ("This product changed my life, highly recommend to everyone!", 1),
    ("Crashed twice today already. Frustrating experience.", -1),
    ("The new design is clean and fast, nice work team 👏", 1),
    ("Battery drain is terrible after the update, please fix.", -1),
    ("Pretty good value for the price honestly.", 0),
    ("Support was quick and solved my issue in minutes. Impressed!", 1),
    ("Still buggy on Android. Disappointed.", -1),
    ("Great camera quality, pictures look stunning at night!", 1),
    ("Overpriced for what you get, looking at alternatives.", -1),
    ("The feature works as expected, no complaints so far.", 0),
    ("Loving the dark mode, so much easier on my eyes 😍 #ui", 1),
    ("Update bricked my device. Absolutely unacceptable.", -1),
    ("Solid performance improvement, feels snappier.", 0),
    ("Best support team out there, shoutout to @helpdesk!", 1),
    ("Why is it still not available in my country? Annoying.", -1),
    ("New update is okay, some things better, some worse.", 0),
    ("Fastest and most reliable release yet. Well done!", 1),
]

_SAMPLE_LOCATIONS = [
    (40.7128, -74.0060),   # New York
    (51.5074, -0.1278),    # London
    (35.6762, 139.6503),   # Tokyo
    (48.8566, 2.3522),     # Paris
    (1.3521, 103.8198),    # Singapore
    (-33.8688, 151.2093),  # Sydney
    (19.4326, -99.1332),   # Mexico City
    (52.5200, 13.4050),    # Berlin
]


def generate_sample_data(n: int = 200) -> pd.DataFrame:
    """Build a synthetic tweet dataset for demo runs without API access."""
    rng = np.random.default_rng(42)
    rows = []
    start = datetime.now(timezone.utc) - timedelta(days=7)
    for i in range(n):
        text, _ = _SAMPLE_TWEETS[rng.integers(len(_SAMPLE_TWEETS))]
        lat, lon = _SAMPLE_LOCATIONS[rng.integers(len(_SAMPLE_LOCATIONS))]
        jitter = rng.normal(0, 0.6, 2)
        rows.append(
            {
                "text": text if i % 7 else f"{text} (#{i})",
                "created_at": start + timedelta(
                    hours=float(rng.integers(0, 7 * 24)), minutes=float(rng.integers(0, 60))
                ),
                "latitude": lat + jitter[0],
                "longitude": lon + jitter[1],
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# CSV loading with schema validation and encoding fallback
# ----------------------------------------------------------------------------
def load_csv(file) -> pd.DataFrame:
    """
    Load an uploaded CSV robustly.

    Tries UTF-8, falls back to latin-1; validates that a text-like column
    exists (or asks the user to pick one later). Raises ValueError with a
    clear message on empty or unreadable files.
    """
    raw = file.getvalue() if hasattr(file, "getvalue") else file.read()
    if not raw:
        raise ValueError("The uploaded file is empty.")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            if df.empty:
                raise ValueError("The CSV contains no data rows.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse CSV: {exc}") from exc
    raise ValueError(f"Could not read the file with common encodings: {last_error}")


def detect_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Find the first column in `df` matching any candidate name (case-insensitive)."""
    lowered = {c.lower().strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return None


def standardize_dataframe(df: pd.DataFrame, text_col: Optional[str] = None) -> pd.DataFrame:
    """
    Normalize an input DataFrame to the app's schema.

    Produces columns: text, created_at (datetime), latitude, longitude.
    Raises ValueError when no text column can be identified.
    """
    df = df.copy()
    text_col = text_col or detect_column(df, TEXT_COLUMN_CANDIDATES)
    if text_col is None:
        raise ValueError(
            f"No text column found. Expected one of {TEXT_COLUMN_CANDIDATES}. "
            f"Available columns: {list(df.columns)}"
        )

    # ---- text: keep only strings, drop empties ----
    df["text"] = df[text_col].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    if df.empty:
        raise ValueError("No non-empty text rows after cleaning.")

    # ---- timestamp: parse if present, otherwise fabricate load-time ----
    date_col = detect_column(df, DATE_COLUMN_CANDIDATES)
    if date_col:
        df["created_at"] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    else:
        df["created_at"] = pd.Timestamp.now(tz=timezone.utc)

    # ---- geo coordinates ----
    lat_col = detect_column(df, LAT_COLUMN_CANDIDATES)
    lon_col = detect_column(df, LON_COLUMN_CANDIDATES)
    if lat_col and lon_col:
        df["latitude"] = pd.to_numeric(df[lat_col], errors="coerce")
        df["longitude"] = pd.to_numeric(df[lon_col], errors="coerce")
    else:
        df["latitude"] = np.nan
        df["longitude"] = np.nan

    # Drop rows with no timestamp and no usable text timestamps.
    df = df.dropna(subset=["created_at"]) if df["created_at"].notna().any() else df
    return df[["text", "created_at", "latitude", "longitude"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Text preprocessing
# ----------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
USER_RE = re.compile(r"@\w+")
MULTISPACE_RE = re.compile(r"\s+")

HASHTAG_RE = re.compile(r"#(\w+)")
MENTION_RE = re.compile(r"@(\w+)")


def clean_text(text: str, keep_hashtags: bool = True) -> str:
    """Normalize a tweet: strip URLs/mentions, collapse whitespace, lowercase."""
    text = URL_RE.sub(" ", text)
    text = USER_RE.sub(" ", text)
    if not keep_hashtags:
        text = HASHTAG_RE.sub(r"\1", text)  # keep words, drop the '#'
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


# ----------------------------------------------------------------------------
# Sentiment models (each maps text -> (label, score)) where score is a
# continuous polarity in [-1, 1] and label in {positive, neutral, negative}.
# ----------------------------------------------------------------------------
def _label_from_score(score: float, pos_t: float = 0.05, neg_t: float = -0.05) -> str:
    if score > pos_t:
        return "positive"
    if score < neg_t:
        return "negative"
    return "neutral"


def analyze_vader(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """VADER lexicon scoring. Very fast; tuned for social media language."""
    if not VADER_AVAILABLE:
        raise RuntimeError("vaderSentiment is not installed. Run: pip install vaderSentiment")
    analyzer = SentimentIntensityAnalyzer()
    scores = np.array([analyzer.polarity_scores(t)["compound"] for t in texts])
    labels = [_label_from_score(s) for s in scores]
    return labels, scores


def analyze_textblob(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """TextBlob polarity scoring. Simple and dependency-light."""
    if not TEXTBLOB_AVAILABLE:
        raise RuntimeError("textblob is not installed. Run: pip install textblob")
    scores = np.array([TextBlob(t).sentiment.polarity for t in texts])
    labels = [_label_from_score(s) for s in scores]
    return labels, scores


@st.cache_resource(show_spinner="Loading transformer sentiment model...")
def load_transformer_pipeline():
    """Load and cache the Hugging Face sentiment pipeline (loaded once per session)."""
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "transformers/torch are not installed. "
            "Run: pip install torch transformers"
        ) from exc
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=device,
    )


def analyze_transformer(texts: list[str], batch_size: int = 64) -> tuple[list[str], np.ndarray]:
    """
    ML-based sentiment with a Twitter-fine-tuned RoBERTa model.

    Inference is batched for throughput; truncated to 512 tokens implicitly
    by the tokenizer. Maps the model's 3-class output to a [-1, 1] score.
    """
    pipe = load_transformer_pipeline()
    label_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    labels, scores = [], []
    results = pipe(texts, batch_size=batch_size, truncation=True)
    for res in results:
        label = str(res["label"]).lower()
        if label not in label_map:
            # Some model variants return LABEL_0/1/2
            label = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}.get(label, "neutral")
        labels.append(label)
        scores.append(label_map[label] * float(res["score"]))
    return labels, np.array(scores)


@st.cache_resource(show_spinner="Training scikit-learn model...")
def train_sklearn_model(texts: list[str], labels: list[str]):
    """Train a TF-IDF + Logistic Regression classifier on provided labeled data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(texts, labels)
    try:
        cv = cross_val_score(pipeline, texts, labels, cv=min(5, len(set(labels))), scoring="accuracy")
        accuracy = float(cv.mean())
    except Exception:
        accuracy = float("nan")
    return pipeline, accuracy


def analyze_sklearn(texts: list[str], train_df: Optional[pd.DataFrame] = None) -> tuple[list[str], np.ndarray]:
    """
    ML-based sentiment via scikit-learn.

    If `train_df` contains a label column (label/sentiment/class), trains a
    classifier on it and predicts the new texts. Otherwise falls back to
    TextBlob weak labels as training data (bootstrap mode).
    """
    label_col = None
    if train_df is not None:
        label_col = detect_column(train_df, ["label", "sentiment", "class", "polarity", "target"])

    if label_col is not None:
        train_texts = train_df["text"].astype(str).tolist()
        train_labels = train_df[label_col].astype(str).str.lower().str.strip().tolist()
    elif TEXTBLOB_AVAILABLE:
        st.info("No label column found: bootstrapping labels with TextBlob (weak supervision).")
        train_texts = train_df["text"].astype(str).tolist() if train_df is not None else texts
        train_texts = [clean_text(t) for t in train_texts]
        train_labels, _ = analyze_textblob(train_texts)
    else:
        raise RuntimeError(
            "Scikit-learn mode needs a labeled dataset (a label/sentiment column) "
            "or TextBlob installed for weak-supervision bootstrapping."
        )

    model, accuracy = train_sklearn_model(train_texts, train_labels)
    if not np.isnan(accuracy):
        st.caption(f"Model cross-validated accuracy: {accuracy:.1%}")
    preds = model.predict(texts)
    proba = model.predict_proba(texts)
    classes = list(model.classes_)
    # Confidence-signed score: P(positive) - P(negative).
    scores = np.array(
        [
            proba[i, classes.index(c)] * (1 if c in ("positive", "pos", "1", "4") else (-1 if c in ("negative", "neg", "0") else 0))
            for i, c in enumerate(preds)
        ]
    )
    return [str(p) for p in preds], scores


# ----------------------------------------------------------------------------
# Analysis pipeline
# ----------------------------------------------------------------------------
def run_sentiment_analysis(df: pd.DataFrame, model_name: str, train_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    Apply the selected sentiment model to the standardized DataFrame.

    Returns a copy of `df` with added columns: clean_text, sentiment, score.
    """
    df = df.copy()
    df["clean_text"] = df["text"].map(clean_text)

    texts = df["clean_text"].tolist()
    model_map: dict[str, Callable] = {
        MODEL_VADER: lambda t: analyze_vader(t),
        MODEL_TEXTBLOB: lambda t: analyze_textblob(t),
        MODEL_TRANSFORMER: lambda t: analyze_transformer(t),
        MODEL_SKLEARN: lambda t: analyze_sklearn(t, train_df),
    }
    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}")

    labels, scores = model_map[model_name](texts)
    df["sentiment"] = labels
    df["score"] = scores
    return df


# ----------------------------------------------------------------------------
# Visualizations
# ----------------------------------------------------------------------------
def plot_sentiment_pie(df: pd.DataFrame) -> go.Figure:
    """Pie chart of sentiment class distribution."""
    counts = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"]).fillna(0)
    fig = px.pie(
        values=counts.values,
        names=counts.index,
        color=counts.index,
        color_discrete_map=SENTIMENT_COLORS,
        hole=0.45,
        title="Sentiment Distribution",
    )
    fig.update_traces(textinfo="percent+label")
    return fig


def plot_score_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of continuous sentiment scores."""
    fig = px.histogram(
        df, x="score", nbins=40, color="sentiment", color_discrete_map=SENTIMENT_COLORS,
        title="Sentiment Score Histogram", labels={"score": "Sentiment score (-1 to 1)"},
    )
    return fig


def plot_time_series(df: pd.DataFrame, freq: str = "1h") -> go.Figure:
    """Time-series of average sentiment score and tweet volume over time."""
    ts = (
        df.set_index("created_at")
        .resample(freq)
        .agg(avg_score=("score", "mean"), volume=("score", "size"))
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts["created_at"], y=ts["avg_score"], name="Average score",
            mode="lines+markers", line=dict(color="#3498db"),
        )
    )
    fig.add_trace(
        go.Bar(
            x=ts["created_at"], y=ts["volume"], name="Tweet volume",
            yaxis="y2", marker_color="#bdc3c7", opacity=0.4,
        )
    )
    fig.update_layout(
        title="Sentiment Over Time",
        yaxis=dict(title="Average sentiment score", range=[-1, 1]),
        yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def render_wordcloud(df: pd.DataFrame, sentiment: str) -> None:
    """Render a word cloud for one sentiment class (or 'all')."""
    if not WORDCLOUD_AVAILABLE:
        st.warning("wordcloud is not installed. Run: pip install wordcloud")
        return
    subset = df if sentiment == "all" else df[df["sentiment"] == sentiment]
    text = " ".join(subset["clean_text"].astype(str))
    if not text.strip():
        st.info(f"No tweets in class '{sentiment}'.")
        return
    wc = WordCloud(
        width=800, height=400, background_color="white",
        colormap=("Greens" if sentiment == "positive" else "Reds" if sentiment == "negative" else "Grays"),
    ).generate(text)
    st.image(wc.to_array(), use_container_width=True)


def plot_top_hashtags_mentions(df: pd.DataFrame) -> Optional[go.Figure]:
    """Horizontal bar chart of the top 15 hashtags and mentioned users."""
    hashtags: list[str] = []
    mentions: list[str] = []
    for text in df["text"]:
        hashtags += [h.lower() for h in HASHTAG_RE.findall(text)]
        mentions += [m.lower() for m in MENTION_RE.findall(text)]

    if not hashtags and not mentions:
        return None

    fig = go.Figure()
    if hashtags:
        top = pd.Series(hashtags).value_counts().head(15)
        fig.add_trace(go.Bar(y=top.index[::-1], x=top.values[::-1], name="Hashtags", orientation="h", marker_color="#9b59b6"))
    if mentions:
        top = pd.Series(mentions).value_counts().head(15)
        fig.add_trace(go.Bar(y=top.index[::-1], x=top.values[::-1], name="Mentions", orientation="h", marker_color="#f39c12"))

    fig.update_layout(
        barmode="group", title="Top Hashtags & Mentions",
        height=max(360, 20 * (15 if hashtags else 0) + 80), yaxis=dict(automargin=True),
    )
    return fig


def render_sentiment_map(df: pd.DataFrame) -> None:
    """Folium digital map: tweet locations colored by sentiment, clustered."""
    if not FOLIUM_AVAILABLE:
        st.warning("Install folium + streamlit-folium to enable the map view: pip install folium streamlit-folium")
        return
    geo = df.dropna(subset=["latitude", "longitude"])
    if geo.empty:
        st.info("No geotagged tweets in this dataset, so the map view is unavailable.")
        return

    color_map = {"positive": "green", "neutral": "gray", "negative": "red"}
    fmap = folium.Map(location=[geo["latitude"].mean(), geo["longitude"].mean()], zoom_start=2, tiles="CartoDB positron")
    cluster = FastMarkerCluster([])
    cluster.add_to(fmap)
    for _, row in geo.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=5,
            color=color_map.get(row["sentiment"], "blue"),
            fill=True,
            fill_opacity=0.7,
            tooltip=f"{row['sentiment'].title()} ({row['score']:+.2f}): {row['text'][:120]}",
        ).add_to(cluster)
    st_folium(fmap, height=520, use_container_width=True)


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Twitter/X Sentiment Analyzer", page_icon="🐦", layout="wide")

st.title("🐦 Twitter/X Sentiment Analyzer")
st.caption(
    "Interactive sentiment analysis of social media data with switchable AI models, "
    "live visualizations, and a geographic sentiment map."
)


def render_model_availability() -> None:
    """Show which model backends are importable in the current environment."""
    def _importable(module: str) -> bool:
        try:
            __import__(module)
            return True
        except ImportError:
            return False

    status = [
        ("VADER", VADER_AVAILABLE),
        ("TextBlob", TEXTBLOB_AVAILABLE),
        ("Transformers", _importable("transformers")),
        ("Scikit-learn", _importable("sklearn")),
        ("Tweepy", TWEEPY_AVAILABLE),
        ("WordCloud", WORDCLOUD_AVAILABLE),
        ("Folium", FOLIUM_AVAILABLE),
    ]
    cols = st.columns(len(status))
    for col, (name, ok) in zip(cols, status):
        col.markdown(f"{'✅' if ok else '❌'} **{name}**")


with st.expander("Environment / model availability", expanded=False):
    render_model_availability()

# ============================================================================
# SECTION 1: DATA INPUT
# ============================================================================
st.header("1️⃣ Data Input")

input_mode = st.radio(
    "Choose a data source",
    ["📁 CSV upload", "🛰️ Twitter/X API", "🧪 Sample data"],
    horizontal=True,
    help="CSV upload works offline; the API needs a bearer token with read access.",
)

raw_df: Optional[pd.DataFrame] = None
train_source_df: Optional[pd.DataFrame] = None
tweets: Optional[pd.DataFrame] = None  # standardized
upload_for_training: Optional[pd.DataFrame] = None

if input_mode == "📁 CSV upload":
    uploaded = st.file_uploader("Upload a CSV with tweets", type=["csv"])
    text_col_override: Optional[str] = None
    if uploaded is not None:
        try:
            raw_df = load_csv(uploaded)
            st.success(f"Loaded {len(raw_df):,} rows.")
            detected = detect_column(raw_df, TEXT_COLUMN_CANDIDATES)
            text_col_override = st.selectbox(
                "Text column",
                list(raw_df.columns),
                index=list(raw_df.columns).index(detected) if detected else 0,
            )
            # Optional: use a labeled column in the CSV for the scikit-learn model.
            if detect_column(raw_df, ["label", "sentiment", "class", "polarity", "target"]):
                use_labels = st.checkbox("Use label column to train the ML (scikit-learn) model")
                if use_labels:
                    upload_for_training = raw_df
        except ValueError as exc:
            st.error(f"CSV error: {exc}")
            raw_df = None

elif input_mode == "🛰️ Twitter/X API":
    st.markdown(
        "Recent search covers the **last 7 days**. Credentials are read from "
        "Streamlit secrets or environment variables (`TWITTER_BEARER_TOKEN`, ...)."
    )
    api_query = st.text_input(
        "Search query (keywords / hashtags)",
        value="python OR data science -is:retweet lang:en",
        help="Supports Twitter query operators, e.g. #python -is:retweet lang:en.",
    )
    api_max = st.slider("Max tweets to fetch", 10, 500, 200, step=10)
    auto_refresh = st.checkbox("Near-real-time polling (auto-refresh every 60s)", value=False)
    if st.button("🚀 Fetch tweets", type="primary"):
        with st.spinner("Fetching tweets from Twitter/X..."):
            try:
                raw_df = fetch_tweets_twitter_api(api_query, api_max, load_credentials())
                st.success(f"Fetched {len(raw_df):,} tweets.")
            except RuntimeError as exc:
                st.error(str(exc))
                raw_df = None
    if auto_refresh:
        # Lightweight near-real-time polling: re-fetch after 60s and rerun.
        st.caption(f"Polling enabled: re-fetching {api_max} tweets every 60 s. Press Stop to halt.")
        time.sleep(60)
        st.rerun()

elif input_mode == "🧪 Sample data":
    st.info("Using a built-in synthetic dataset (200 tweets over 7 days).")
    if st.button("Generate sample data", type="primary"):
        raw_df = generate_sample_data(200)

# --- Standardize whatever source we got -------------------------------------
if raw_df is not None:
    try:
        chosen_text_col = text_col_override if input_mode == "📁 CSV upload" else None
        tweets = standardize_dataframe(raw_df, chosen_text_col)
        st.dataframe(tweets.head(20), use_container_width=True)
    except ValueError as exc:
        st.error(f"Data validation error: {exc}")
        tweets = None

# ============================================================================
# SECTION 2: ANALYSIS CONFIGURATION
# ============================================================================
st.header("2️⃣ Analysis")

available_models = {
    MODEL_VADER: VADER_AVAILABLE,
    MODEL_TEXTBLOB: TEXTBLOB_AVAILABLE,
    MODEL_TRANSFORMER: True,   # validated at call time with a friendly error
    MODEL_SKLEARN: True,
}
model_choice = st.selectbox(
    "Sentiment model",
    list(available_models.keys()),
    format_func=lambda m: ("🔒 " if not available_models[m] else "") + m,
    help="Rule-based models are instant; ML models are more accurate but heavier.",
)

col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    map_enabled = st.checkbox("Show geographic sentiment map", value=FOLIUM_AVAILABLE)
with col_cfg2:
    ts_freq = st.selectbox("Time-series bucket", ["1min", "15min", "1h", "6h", "1D"], index=2)

run_btn = st.button("🔍 Run sentiment analysis", type="primary", disabled=tweets is None)

results: Optional[pd.DataFrame] = None
if tweets is not None and (run_btn or "analysis_done" in st.session_state):
    if tweets is not None and run_btn:
        st.session_state["analysis_done"] = True
    with st.spinner("Analyzing sentiment..."):
        try:
            results = run_sentiment_analysis(tweets, model_choice, upload_for_training)
        except RuntimeError as exc:
            st.error(f"Model error: {exc}")
        except Exception as exc:  # noqa: BLE001 - keep UI alive
            logger.exception("Analysis failed")
            st.error(f"Analysis failed unexpectedly: {exc}")

# ============================================================================
# SECTION 3: RESULTS & VISUALIZATION
# ============================================================================
if results is not None:
    st.header("3️⃣ Results & Visualization")

    # ---- Key metrics ----
    n = len(results)
    dist = results["sentiment"].value_counts(normalize=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tweets analyzed", f"{n:,}")
    m2.metric("Positive", f"{dist.get('positive', 0):.1%}")
    m3.metric("Neutral", f"{dist.get('neutral', 0):.1%}")
    m4.metric("Negative", f"{dist.get('negative', 0):.1%}")

    # ---- Charts row 1: pie + histogram ----
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_sentiment_pie(results), use_container_width=True)
    with c2:
        st.plotly_chart(plot_score_histogram(results), use_container_width=True)

    # ---- Time series ----
    if results["created_at"].notna().any():
        st.plotly_chart(plot_time_series(results, ts_freq), use_container_width=True)

    # ---- Word clouds ----
    if WORDCLOUD_AVAILABLE:
        wc_tabs = st.tabs(["All", "Positive", "Neutral", "Negative"])
        for tab, key in zip(wc_tabs, ["all", "positive", "neutral", "negative"]):
            with tab:
                render_wordcloud(results, key)

    # ---- Hashtags / mentions ----
    hm_fig = plot_top_hashtags_mentions(results)
    if hm_fig:
        st.plotly_chart(hm_fig, use_container_width=True)

    # ---- Digital map ----
    if map_enabled:
        st.subheader("🗺️ Geographic Sentiment Map")
        render_sentiment_map(results)

    # ---- Explorer + export ----
    st.subheader("📄 Tweet Explorer")
    sent_filter = st.multiselect(
        "Filter by sentiment", ["positive", "neutral", "negative"],
        default=["positive", "neutral", "negative"],
    )
    search = st.text_input("Search text contains", value="")
    filtered = results[results["sentiment"].isin(sent_filter)]
    if search:
        filtered = filtered[filtered["text"].str.contains(search, case=False, na=False)]
    st.dataframe(
        filtered[["created_at", "sentiment", "score", "text"]],
        use_container_width=True, height=400,
    )
    st.download_button(
        "⬇️ Download results as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"sentiment_results_{datetime.now():%Y%m%d_%H%M%S}.csv",
        mime="text/csv",
    )
elif tweets is None:
    st.info("Load a dataset in Section 1 to begin.")