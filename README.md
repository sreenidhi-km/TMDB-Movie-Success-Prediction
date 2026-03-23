# TMDB Movie Success Prediction (2021–2025)

Portfolio-grade ML project aligned to professor rubric with a polished React + FastAPI dashboard.

## Features

- **Predictive Modeling**: 4 supervised models (Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting)
- **Unsupervised Clustering**: KMeans + DBSCAN with quality metrics
- **Interactive Dashboard**: React frontend with FastAPI backend
- **SHAP Explainability**: Feature importance and prediction explanations

## Rubric Alignment

| Requirement | Status |
|-------------|--------|
| Problem definition | ✅ Temporal holdout (2025 test set) |
| Preprocessing & cleaning | ✅ Missing value handling, feature engineering |
| EDA | ✅ Interactive charts, statistics |
| 4 supervised models | ✅ LR, RF, ET, HGB with tuning |
| Clustering | ✅ KMeans + DBSCAN |
| Evaluation | ✅ F1, Precision, Recall, Accuracy |
| SHAP explainability | ✅ Feature importance + prediction drivers |

## Tech Stack

- **Backend**: FastAPI (Python)
- **Frontend**: React 19 + TypeScript + Vite + Tailwind CSS v4
- **ML**: scikit-learn, SHAP, pandas
- **Charts**: Recharts (interactive)

## Quick Start

```bash
# Start backend
cd tmdb-movie-success-prediction
python backend.py

# Start frontend (in another terminal)
cd frontend
npm run dev
```

Then open http://localhost:5173

## Project Structure

```
tmdb-movie-success-prediction/
├── backend.py              # FastAPI server
├── frontend/               # React dashboard
│   ├── src/
│   │   ├── App.tsx        # Main app (4 pages)
│   │   └── App.css        # Animations
│   └── package.json
├── src/tmdb_success/       # ML pipeline
│   ├── data.py            # Dataset loading
│   ├── preprocessing.py   # Feature engineering
│   ├── modeling.py        # Model training
│   ├── clustering.py      # Unsupervised
│   └── explainability.py  # SHAP
├── tests/                 # 20 tests, 91% coverage
├── artifacts/             # Model outputs
└── pyproject.toml         # Python config
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/overview` | Dataset stats |
| `GET /api/eda` | EDA data (charts) |
| `GET /api/models` | Model metrics |
| `GET /api/importance` | Feature importance |
| `GET /api/clustering` | Cluster metrics |
| `POST /api/predict` | Make prediction |
| `GET /api/options` | Genre/language options |
| `GET /api/health` | Health check |

## Running Tests

```bash
pytest --cov=src --cov-fail-under=80
```

## Build for Production

```bash
cd frontend
npm run build
```

The built files are in `frontend/dist/`.

---

**Dataset**: 232,586 movies (2021–2025), 21 features  
**Best Model**: Logistic Regression (F1 = 42.5%)  
**Success Rate**: 28.3%
