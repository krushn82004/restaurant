# Restaurant Recommendation System

A professional content-based restaurant recommendation system built with Python, machine learning, and Flask.

## Project Flow

1. Data Collection
   - Load the restaurant dataset from `dataset/zomato.csv`, `flask/zomato.csv`, or `dataset/zomato.csv.zip`.

2. Data Pre-processing
   - Clean ratings, votes, costs, and text columns.
   - Standardize missing values and remove duplicates.

3. Exploratory Data Analysis
   - Inspect restaurant names, cuisines, locations, ratings, and pricing.
   - Measure catalog size and coverage.

4. Data Visualization
   - Use notebooks or external plots to inspect cuisine frequency, pricing bands, and location density.

5. Content-Based Filtering
   - Build restaurant "tags" from cuisines, restaurant type, location, and service features.
   - Convert tags into TF-IDF vectors.
   - Rank similar restaurants using cosine similarity.

6. Application Building
   - Serve the recommender with Flask.
   - Render results in a responsive HTML interface.

## How It Works

- The build script generates a compact ML artifact at `artifacts/restaurant_recommender.pkl`.
- The Flask app loads the artifact and recommends the top matching restaurants for a selected seed restaurant.
- A JSON API is also available for integration with other apps.

## Setup

```bash
pip install -r requirements.txt
```

## Build the Model

```bash
python build_recommender.py
```

## Run the App

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5001
```

## API

```text
GET /api/recommendations?restaurant_name=Jalsa
```

## Notes

- If the dataset is large, the build script reads only the columns needed for recommendation.
- Recommendations are content-based, not collaborative. This means they depend on restaurant attributes, not user history.
