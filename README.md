# ✈️ Flight Delay Prediction — End-to-End ML Pipeline

**[Live Demo](https://tarnished-byte.github.io/Flight-Delay-Prediction/)** · **[API Docs](https://flight-delay-api-xxxx.onrender.com/docs)** · **[Repo](https://github.com/Tarnished-byte/Flight-Delay-Prediction)**

> Note: the API is hosted on Render's free tier and sleeps after ~15 min of inactivity — the first request after idle time may take 30-60s to wake it up.

Predicts whether a US domestic flight will depart more than 15 minutes late, using only information known **before** the flight departs (schedule, route, carrier, airport — no live weather or ATC data, by design).

Built as a full production-style ML pipeline: data cleaning → feature engineering → model training with experiment tracking → REST API → containerization → CI → public deployment — the same lifecycle used for real ML systems in industry.

## Problem & Motivation

Airlines and airports want to flag high-risk flights ahead of time (e.g. to proactively notify passengers or adjust staffing). This project frames that as a binary classification problem and builds the full pipeline around it, not just a model in a notebook.

**Target:** `is_delayed` — `1` if `DEP_DELAY > 15 minutes`, else `0`
**Metric priority:** ROC-AUC / PR-AUC / recall — the data is ~80/20 imbalanced, so accuracy alone is not meaningful here.

## Dataset

[Flight Delay and Cancellation Data (2019–2023)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023) — `flights_sample_3m.csv`, ~3M rows of US DOT on-time performance data.

## Architecture

```
raw CSV (Kaggle)
   │
   ▼
src/data/clean_data.py          removes cancelled/diverted flights, drops leakage
   │                            columns, handles missing values
   ▼
notebooks/eda.ipynb             exploration — delay patterns by hour, airline, route
   │
   ▼
src/features/build_features.py  time-based split, cyclical time encoding,
   │                            leakage-safe smoothed target encoding
   ▼
src/models/train.py             XGBoost + MLflow experiment tracking,
   │                            saves model + preprocessor + encoding maps
   ▼
src/api/main.py                 FastAPI serving, CORS-enabled
   │
   ├──► Dockerfile              containerized, deployed on Render
   │
   └──► index.html              static frontend, deployed on GitHub Pages,
                                 calls the live API directly from the browser
```

`.github/workflows/ci.yml` runs the test suite and verifies the Docker image builds on every push.

## Key engineering decisions

- **Leakage removal:** dropped every column only knowable during/after the flight (`ARR_DELAY`, `TAXI_OUT`, `DEP_TIME`, delay-cause breakdowns, etc.) — including these would let the model "see the answer."
- **Time-based train/test split**, not random — trains on earlier flights, tests on later ones, matching how the model is actually used (predicting forward in time). A random split would leak future patterns into training.
- **Leakage-safe smoothed target encoding** for high-cardinality categoricals (airline, origin, destination, route): `smoothed_mean = (n·category_mean + m·global_mean) / (n + m)`, fit on training data only, protects rare categories from noisy raw averages, and falls back to the global mean for categories unseen at inference time.
- **No feature scaling** — XGBoost is tree-based and doesn't need it; kept the preprocessing pipeline minimal by design.
- **CORS-enabled API** so a statically hosted frontend (different origin/domain) can call it directly from the browser.

## Results

| Model | ROC-AUC | PR-AUC | Recall (delayed) | Precision (delayed) |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.65 | – | 0.60 | 0.25 |
| XGBoost (final) | 0.68 | 0.38 | 0.67 | 0.32 |

Baseline positive rate is ~18-20%, so a PR-AUC of 0.38 is roughly 2x better than random guessing on this imbalanced target.

**Top features:** scheduled departure hour (cyclical encoding), departure period (morning/afternoon/evening/night), and route/carrier historical delay rate dominate — time-of-day is the single strongest driver, ahead of airline or route identity.

## Error analysis

- **By time of day:** error rate is lowest in the morning (~0.19) and highest in the evening (~0.57) — consistent with delays cascading through the day as aircraft and crew rotations fall behind schedule.
- **By airline:** budget/leisure carriers (Allegiant, JetBlue, Frontier, Spirit) show the highest error rates. Likely explanation: these carriers run tighter aircraft rotations, so their delays are driven by upstream mechanical/rotation issues this model has no visibility into (no tail-number or previous-leg-delay data available in this dataset).

**Known limitation:** the model uses only scheduling data — no live weather, no air traffic control conditions, no aircraft rotation history. This caps achievable accuracy; a production system would ideally join weather and tail-number rotation data to close this gap.

## Try it

**Live demo:** [tarnished-byte.github.io/Flight-Delay-Prediction](https://tarnished-byte.github.io/Flight-Delay-Prediction/) — fill in a flight and get a live delay probability.

**Example request:**
```json
POST /predict
{
  "FL_DATE": "2024-06-15",
  "AIRLINE": "Southwest Airlines Co.",
  "ORIGIN": "ORD",
  "DEST": "LAX",
  "CRS_DEP_TIME": 1830,
  "CRS_ARR_TIME": 2045,
  "CRS_ELAPSED_TIME": 255,
  "DISTANCE": 1745
}
```
```json
{
  "delay_probability": 0.7704,
  "predicted_delayed": true
}
```

## Run it locally

### 1. Clone and install
```bash
git clone https://github.com/Tarnished-byte/Flight-Delay-Prediction.git
cd Flight-Delay-Prediction
pip install -r requirements.txt
```

### 2. Get the data
Download `flights_sample_3m.csv` from Kaggle (link above) and place it at:
```
data/raw/flights_sample_3m.csv
```

### 3. Run the pipeline
```bash
python -m src.data.clean_data
python -m src.models.train
```

### 4. Serve the API
```bash
uvicorn src.api.main:app --reload
```
Visit `http://localhost:8000/docs` to test `/predict` interactively.

### 5. Or run via Docker
```bash
docker build -t flight-delay-api .
docker run -p 8000:8000 flight-delay-api
```

### 6. Open the frontend
Open `index.html` directly, or serve it locally:
```bash
python -m http.server 5500
```
Then visit `http://localhost:5500/index.html`. Update the `API_URL` constant inside `index.html` if pointing at a local vs. deployed API.

## Testing

```bash
pytest tests/ -v
```
13 unit tests covering feature engineering correctness (time extraction, cyclical encoding bounds, route construction) and — most importantly — the leakage-safety guarantees of the target encoding (rare categories are pulled toward the global mean, unseen categories at inference fall back safely rather than erroring).

CI (GitHub Actions) runs this test suite and verifies the Docker image builds on every push — see the Actions tab.

## Experiment tracking

All training runs are logged with MLflow (hyperparameters, metrics, model artifacts). View locally:
```bash
mlflow ui
```

## Deployment

- **Backend (API):** Dockerized FastAPI app deployed on [Render](https://render.com), free tier
- **Frontend:** static HTML/CSS/JS deployed on GitHub Pages, calls the Render API directly from the browser
- These two are independently deployed and only connected at runtime via a `fetch()` call in the frontend's JavaScript — a standard split-deployment pattern for modern web apps

## Project structure

```
├── data/
│   ├── raw/                   # place flights_sample_3m.csv here (not tracked in git)
│   └── processed/             # cleaned data, generated by clean_data.py
├── notebooks/
│   ├── eda.ipynb              # exploration only
│   └── model.ipynb
├── src/
│   ├── data/clean_data.py     # missing values, leakage removal
│   ├── features/build_features.py  # feature engineering, target encoding, preprocessing
│   ├── models/train.py        # training + MLflow tracking
│   └── api/main.py            # FastAPI serving, CORS-enabled
├── tests/
│   └── test_build_features.py # unit tests for the feature pipeline
├── models/                    # saved model artifact (committed for deployment)
├── index.html                 # frontend UI
├── Dockerfile
├── requirements.txt
├── pytest.ini
└── .github/workflows/ci.yml
```

## What's next

- Join weather data (NOAA) for stronger signal
- Add tail-number-based rotation features (previous-leg delay cascading)
- Move hardcoded paths/hyperparameters into a `configs/config.yaml`
- Add prediction/data drift monitoring in production