
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "processed" / "train.npz"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

data = np.load(TRAIN_FILE)

X_train = data["X"]
y_train = data["y"]

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

joblib.dump(model, MODEL_DIR / "model.pkl")

print("Обучение модели завершено.")
print(f"Количество обучающих записей: {len(X_train)}")
print("Модель сохранена в models/model.pkl")
