import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Dane
data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Pipeline: skalowanie + regresja
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
pipe.fit(X_train, y_train)

# Ewaluacja
preds = pipe.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
print(f"R²:   {r2_score(y_test, preds):.4f}")
print(f"RMSE: {rmse:.4f}  (w jednostkach 100k USD)")

# Zapis modelu + metadanych (kolejność cech!)
artifact = {"model": pipe, "features": feature_names}
joblib.dump(artifact, "model.joblib", compress=3)
print("Zapisano model.joblib")