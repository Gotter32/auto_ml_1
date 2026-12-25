
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "models" / "model.pkl"
TEST_FILE = BASE_DIR / "processed" / "test.npz"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

model = joblib.load(MODEL_FILE)

data = np.load(TEST_FILE)

X_test = data["X"]
y_test = data["y"]

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

results = pd.DataFrame({
    "actual_temperature": y_test,
    "predicted_temperature": predictions
})

results.to_csv(RESULTS_DIR / "predictions.csv", index=False)

print("\nРезультаты тестирования:")
print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2:   {r2:.3f}")

print("\nПредсказания сохранены в results/predictions.csv")
