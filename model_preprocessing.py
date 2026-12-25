
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "data" / "train"
TEST_DIR = BASE_DIR / "data" / "test"

PROCESSED_DIR = BASE_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

PROCESSED_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

FEATURES = [
    "day",
    "seasonal_sin",
    "seasonal_cos",
    "humidity",
    "pressure"
]

TARGET = "temperature"


def load_datasets(directory):
    files = sorted(directory.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"Нет CSV-файлов в {directory}")

    datasets = [pd.read_csv(file) for file in files]

    return pd.concat(datasets, ignore_index=True)


train_data = load_datasets(TRAIN_DIR)
test_data = load_datasets(TEST_DIR)

X_train = train_data[FEATURES]
y_train = train_data[TARGET]

X_test = test_data[FEATURES]
y_test = test_data[TARGET]

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

np.savez(
    PROCESSED_DIR / "train.npz",
    X=X_train_scaled,
    y=y_train.to_numpy()
)

np.savez(
    PROCESSED_DIR / "test.npz",
    X=X_test_scaled,
    y=y_test.to_numpy()
)

print("Предобработка завершена.")
print(f"Обучающих записей: {len(X_train)}")
print(f"Тестовых записей: {len(X_test)}")
