from __future__ import annotations

from pathlib import Path
import math
import pickle
import re

import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATHS = [
    BASE_DIR / "artifacts" / "restaurant_recommender.pkl",
    BASE_DIR / "model" / "restaurant_recommender.pkl",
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


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def load_artifacts():
    for path in ARTIFACT_PATHS:
        if path.exists():
            with path.open("rb") as handle:
                payload = pickle.load(handle)
            return (
                payload["df"],
                payload["vocab"],
                payload["idf"],
                payload["document_vectors"],
                payload["document_norms"],
            )
    return None, None, None, None, None


def format_cost(value):
    if pd.isna(value):
        return "N/A"
    try:
        return f"Rs. {int(float(value)):,}"
    except (TypeError, ValueError):
        return str(value)


def parse_numeric_rating(value):
    if pd.isna(value):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        text = normalize_text(value)
        match = re.search(r"(\d+(\.\d+)?)", text)
        return float(match.group(1)) if match else 0.0


def parse_cost_value(value):
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        text = normalize_text(value).replace(",", "")
        match = re.search(r"(\d+(\.\d+)?)", text)
        return float(match.group(1)) if match else None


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


def cosine_similarity_sparse(query_vector, query_norm, document_vectors, document_norms):
    if query_norm == 0:
        return [0.0 for _ in document_vectors]

    scores = []
    for doc_vector, doc_norm in zip(document_vectors, document_norms):
        if doc_norm == 0:
            scores.append(0.0)
            continue

        dot = 0.0
        for index, weight in query_vector.items():
            dot += weight * doc_vector.get(index, 0.0)

        scores.append(dot / (query_norm * doc_norm) if dot else 0.0)

    return scores


def build_recommendations(df, vocab, idf, document_vectors, document_norms, restaurant_name, top_n=6):
    matches = df.index[df["name"] == restaurant_name].tolist()
    if not matches:
        return []

    idx = matches[0]
    row = df.iloc[idx]
    query_text = normalize_text(row.get("tags", ""))
    query_vector, query_norm = build_query_vector(query_text, vocab, idf)
    scores = cosine_similarity_sparse(query_vector, query_norm, document_vectors, document_norms)

    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    results = []

    for candidate_idx, score in ranked:
        if candidate_idx == idx:
            continue

        candidate = df.iloc[candidate_idx]
        results.append(
            {
                "name": candidate["name"],
                "rate": candidate.get("rate_display", "N/A"),
                "rating_value": parse_numeric_rating(candidate.get("rate")),
                "votes": int(candidate["votes"]) if not pd.isna(candidate["votes"]) else 0,
                "cuisines": candidate.get("cuisines", "Unknown"),
                "location": candidate.get("location", "Unknown"),
                "cost": format_cost(candidate.get("approx_cost(for two people)")),
                "cost_value": parse_cost_value(candidate.get("approx_cost(for two people)")),
                "online_order": candidate.get("online_order", "No"),
                "book_table": candidate.get("book_table", "No"),
                "score": round(float(score), 4),
            }
        )

        if len(results) >= top_n:
            break

    return results


def build_stats(df):
    restaurants = sorted(df["name"].dropna().unique().tolist())
    cities = sorted(df["location"].dropna().unique().tolist())
    return restaurants, {
        "restaurants": len(restaurants),
        "cities": int(df["location"].nunique()),
        "cuisines": int(df["cuisines"].nunique()),
        "city_list": cities,
    }


def apply_recommendation_filters(results, filters):
    filtered = results

    city = filters.get("city", "").strip()
    if city:
        filtered = [item for item in filtered if item.get("location") == city]

    cuisine = filters.get("cuisine", "").strip().lower()
    if cuisine:
        filtered = [item for item in filtered if cuisine in item.get("cuisines", "").lower()]

    min_rating = filters.get("min_rating")
    if min_rating is not None:
        filtered = [item for item in filtered if item.get("rating_value", 0.0) >= min_rating]

    if filters.get("online_only"):
        filtered = [item for item in filtered if str(item.get("online_order", "")).strip().lower() == "yes"]

    if filters.get("book_only"):
        filtered = [item for item in filtered if str(item.get("book_table", "")).strip().lower() == "yes"]

    sort_by = filters.get("sort_by", "best_match")
    if sort_by == "top_rated":
        filtered = sorted(filtered, key=lambda item: (item.get("rating_value", 0.0), item.get("votes", 0)), reverse=True)
    elif sort_by == "most_votes":
        filtered = sorted(filtered, key=lambda item: item.get("votes", 0), reverse=True)
    elif sort_by == "cheapest":
        filtered = sorted(
            filtered,
            key=lambda item: (
                item.get("cost_value") is None,
                item.get("cost_value") if item.get("cost_value") is not None else float("inf"),
            ),
        )
    else:
        filtered = sorted(filtered, key=lambda item: item.get("score", 0.0), reverse=True)

    return filtered[:6]


app = Flask(__name__)
df, vocab, idf, document_vectors, document_norms = load_artifacts()


@app.route("/")
def home():
    if df is None:
        return "Model artifacts are missing. Run build_recommender.py first.", 500

    restaurants, stats = build_stats(df)
    return render_template("index.html", restaurants=restaurants, stats=stats, city_list=stats["city_list"], filters={})


@app.route("/predict", methods=["POST"])
def predict():
    if df is None:
        return "Recommendation service is unavailable.", 500

    selected_restaurant = request.form.get("restaurant_name", "").strip()
    restaurants, stats = build_stats(df)
    filters = {
        "city": request.form.get("city", "").strip(),
        "cuisine": request.form.get("cuisine", "").strip(),
        "sort_by": request.form.get("sort_by", "best_match").strip() or "best_match",
        "online_only": request.form.get("online_only") == "on",
        "book_only": request.form.get("book_only") == "on",
        "min_rating": None,
    }

    min_rating_raw = request.form.get("min_rating", "").strip()
    if min_rating_raw:
        try:
            filters["min_rating"] = float(min_rating_raw)
        except ValueError:
            filters["min_rating"] = None

    if not selected_restaurant:
        return render_template(
            "index.html",
            restaurants=restaurants,
            stats=stats,
            city_list=stats["city_list"],
            filters=filters,
            error="Please choose a restaurant name.",
        )

    if selected_restaurant not in set(df["name"].values):
        return render_template(
            "index.html",
            restaurants=restaurants,
            stats=stats,
            city_list=stats["city_list"],
            filters=filters,
            error="Restaurant not found in the catalog.",
        )

    recommendations = build_recommendations(df, vocab, idf, document_vectors, document_norms, selected_restaurant, top_n=30)
    recommendations = apply_recommendation_filters(recommendations, filters)
    selected_row = df[df["name"] == selected_restaurant].iloc[0]

    return render_template(
        "web.html",
        name=selected_restaurant,
        selected={
            "name": selected_row["name"],
            "rate": selected_row.get("rate_display", "N/A"),
            "location": selected_row.get("location", "Unknown"),
            "cuisines": selected_row.get("cuisines", "Unknown"),
            "cost": format_cost(selected_row.get("approx_cost(for two people)")),
        },
        result=recommendations,
        filters=filters,
        error=None if recommendations else "No recommendations could be generated for that restaurant.",
    )


@app.route("/api/recommendations", methods=["GET"])
def api_recommendations():
    if df is None:
        return jsonify({"error": "Model artifacts are missing."}), 500

    restaurant_name = request.args.get("restaurant_name", "").strip()
    if not restaurant_name:
        return jsonify({"error": "restaurant_name is required"}), 400

    recommendations = build_recommendations(df, vocab, idf, document_vectors, document_norms, restaurant_name)
    return jsonify({"restaurant": restaurant_name, "recommendations": recommendations})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
