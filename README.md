# California Housing Prediction API

FastAPI service serving a scikit-learn regression model for California housing prices.

## Stack
- FastAPI + Pydantic for API & validation
- scikit-learn (LinearRegression in a Pipeline with StandardScaler)
- joblib for model serialization
- uv for dependency management

## Quickstart
```bash
uv run python train.py              # train & save model.joblib
uv run uvicorn main:app --reload    # serve API on :8000
uv run python client.py             # test prediction
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger UI.

## Endpoints
- `GET  /`         — health check
- `POST /predict`  — predict house value from 8 features (see `/docs`)