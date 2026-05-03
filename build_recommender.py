from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path
import math
import pickle
import re
import zipfile

import numpy as np
import pandas as pd


csv.field_size_limit(10 ** 9)


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DATASET_CANDIDATES = [
    BASE_DIR / "dataset" / "zomato.csv",
    BASE_DIR / "flask" / "zomato.csv",
    BASE_DIR / "dataset" / "zomato.csv.zip",
]

MAX_RESTAURANTS = 100
MAX_CUISINE_FEATURES = 500
LEVEL_SIZE = 1000

REQUIRED_COLUMNS = [
    "name",
    "rate",
    "votes",
    "location",
    "rest_type",
    "cuisines",
    "approx_cost(for two people)",
    "listed_in(type)",
    "listed_in(city)",
    "online_order",
    "book_table",
]

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "your",
    "you",
    "this",
    "those",
    "these",
    "or",
    "not",
    "have",
    "had",
    "they",
    "their",
    "them",
    "can",
    "if",
    "we",
    "our",
    "i",
    "me",
    "my",
    "but",
    "so",
    "too",
    "very",
    "do",
    "does",
    "did",
    "been",
    "than",
    "then",
}


def find_dataset():
    for path in DATASET_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find a dataset. Expected one of: dataset/zomato.csv, flask/zomato.csv, dataset/zomato.csv.zip"
    )


def iter_dataset_chunks(path: Path, chunksize: int = LEVEL_SIZE):
    usecols = lambda col: col in REQUIRED_COLUMNS or col in {"url", "address", "phone", "reviews_list", "menu_item"}

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_members:
                raise FileNotFoundError(f"No CSV file found inside archive: {path}")

            with zf.open(csv_members[0]) as handle:
                reader = pd.read_csv(
                    handle,
                    usecols=usecols,
                    engine="python",
                    on_bad_lines="skip",
                    chunksize=chunksize,
                )
                for chunk in reader:
                    yield chunk
        return

    reader = pd.read_csv(
        path,
        usecols=usecols,
        engine="python",
        on_bad_lines="skip",
        chunksize=chunksize,
    )
    for chunk in reader:
        yield chunk


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def clean_rate(value):
    text = normalize_text(value)
    if not text or text.upper() in {"NEW", "-"}:
        return np.nan

    match = re.search(r"(\d+(\.\d+)?)", text)
    if not match:
        return np.nan
    return float(match.group(1))


def clean_cost(value):
    text = normalize_text(value)
    if not text:
        return np.nan

    text = text.replace(",", "")
    match = re.search(r"(\d+(\.\d+)?)", text)
    if not match:
        return np.nan
    return float(match.group(1))


def bucket_cost(value):
    if pd.isna(value):
        return "unknown_cost"
    if value < 300:
        return "budget"
    if value < 700:
        return "midrange"
    if value < 1500:
        return "premium"
    return "luxury"


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def build_tags(row):
    parts = [
        row["cuisines"],
        row["rest_type"],
        row["location"],
        row["listed_in(type)"],
        row["listed_in(city)"],
        row["cost_bucket"],
        f"online_{row['online_order']}",
        f"book_{row['book_table']}",
    ]
    return " ".join(normalize_text(part).lower() for part in parts if normalize_text(part))


def build_tfidf_vectors(documents, max_features=12000):
    tokenized_docs = [tokenize(document) for document in documents]

    doc_freq = Counter()
    for tokens in tokenized_docs:
        doc_freq.update(set(tokens))

    ordered_terms = sorted(doc_freq.items(), key=lambda item: (-item[1], item[0]))
    terms = [term for term, _ in ordered_terms[:max_features]]
    vocab = {term: index for index, term in enumerate(terms)}

    n_docs = len(tokenized_docs)
    idf = {
        term: math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0
        for term in terms
    }

    vectors = []
    norms = []

    for tokens in tokenized_docs:
        term_counts = Counter(token for token in tokens if token in vocab)
        if not term_counts:
            vectors.append({})
            norms.append(0.0)
            continue

        total_terms = sum(term_counts.values())
        weighted = {}
        for term, count in term_counts.items():
            term_index = vocab[term]
            tf = count / total_terms
            weighted[term_index] = tf * idf[term]

        norm = math.sqrt(sum(weight * weight for weight in weighted.values()))
        vectors.append(weighted)
        norms.append(norm)

    return vocab, idf, vectors, norms


def build_query_vector(text, vocab, idf):
    tokens = tokenize(text)
    term_counts = {}
    for token in tokens:
        if token in vocab:
            term_counts[token] = term_counts.get(token, 0) + 1

    if not term_counts:
        return {}, 0.0

    total_terms = sum(term_counts.values())
    vector = {}
    for term, count in term_counts.items():
        index = vocab[term]
        tf = count / total_terms
        vector[index] = tf * idf[term]

    norm = math.sqrt(sum(weight * weight for weight in vector.values()))
    return vector, norm


def build_model():
    dataset_path = find_dataset()
    print(f"Loading dataset from {dataset_path}...")

    cleaned_frames = []
    seen_restaurants = set()
    doc_freq = Counter()
    total_documents = 0

    cache_dir = ARTIFACT_DIR / "_level_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    level_files = []

    for level_index, raw_chunk in enumerate(iter_dataset_chunks(dataset_path), start=1):
        print(f"Processing level {level_index}...")
        chunk = raw_chunk.copy()

        for column in REQUIRED_COLUMNS:
            if column not in chunk.columns:
                chunk[column] = ""

        chunk = chunk[REQUIRED_COLUMNS].copy()
        chunk = chunk.drop_duplicates().copy()

        for column in ["name", "location", "rest_type", "cuisines", "listed_in(type)", "listed_in(city)", "online_order", "book_table"]:
            chunk[column] = chunk[column].apply(normalize_text)

        chunk["rate"] = chunk["rate"].apply(clean_rate)
        chunk["votes"] = pd.to_numeric(chunk["votes"], errors="coerce").fillna(0).astype(int)
        chunk["approx_cost(for two people)"] = chunk["approx_cost(for two people)"].apply(clean_cost)
        chunk["rate_display"] = chunk["rate"].fillna(0).map(lambda value: f"{value:.1f}/5" if value else "N/A")
        chunk["cost_bucket"] = chunk["approx_cost(for two people)"].apply(bucket_cost)
        chunk = chunk[chunk["name"].str.len() > 0]
        chunk = chunk.drop_duplicates(subset=["name", "location"]).reset_index(drop=True)
        if chunk.empty:
            continue

        chunk["tags"] = chunk.apply(build_tags, axis=1)

        unique_rows = []
        for _, row in chunk.iterrows():
            restaurant_key = (row["name"], row["location"])
            if restaurant_key in seen_restaurants:
                continue

            seen_restaurants.add(restaurant_key)
            unique_rows.append(row)

        if not unique_rows:
            continue

        chunk = pd.DataFrame(unique_rows).reset_index(drop=True)

        for tags in chunk["tags"].tolist():
            tokens = set(tokenize(tags))
            if tokens:
                doc_freq.update(tokens)
            total_documents += 1

        level_file = cache_dir / f"level_{level_index:03d}.pkl"
        with level_file.open("wb") as handle:
            pickle.dump(chunk, handle, protocol=pickle.HIGHEST_PROTOCOL)
        level_files.append(level_file)

    if not level_files:
        raise ValueError("No usable restaurant rows were found in the dataset.")

    print("Building TF-IDF vocabulary from levels...")
    ordered_terms = sorted(doc_freq.items(), key=lambda item: (-item[1], item[0]))
    terms = [term for term, _ in ordered_terms[:MAX_CUISINE_FEATURES]]
    vocab = {term: index for index, term in enumerate(terms)}
    idf = {
        term: math.log((1 + total_documents) / (1 + doc_freq[term])) + 1.0
        for term in terms
    }

    print("Building vectors level by level...")
    for level_file in level_files:
        with level_file.open("rb") as handle:
            cleaned_frames.append(pickle.load(handle))

    df = pd.concat(cleaned_frames, ignore_index=True)

    document_vectors = []
    document_norms = []
    for tags in df["tags"].tolist():
        query_vector, query_norm = build_query_vector(tags, vocab, idf)
        document_vectors.append(query_vector)
        document_norms.append(query_norm)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACT_DIR / "restaurant_recommender.pkl"
    with artifact_path.open("wb") as handle:
        pickle.dump(
            {
                "df": df,
                "vocab": vocab,
                "idf": idf,
                "document_vectors": document_vectors,
                "document_norms": document_norms,
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(f"Saved model artifacts to {artifact_path}")
    print(f"Restaurants: {len(df)}")
    print(f"Cities: {df['location'].nunique()}")
    print(f"Cuisines: {df['cuisines'].nunique()}")
    print(f"TF-IDF features: {len(vocab)}")


if __name__ == "__main__":
    build_model()
