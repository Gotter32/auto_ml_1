
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "data" / "train"
TEST_DIR = BASE_DIR / "data" / "test"

TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)


def create_dataset(filename, directory, base_temp, amplitude, trend, noise, seed):
    rng = np.random.default_rng(seed)

    days = np.arange(1, 366)

    seasonal = np.sin(2 * np.pi * days / 365)
    seasonal_cos = np.cos(2 * np.pi * days / 365)

    humidity = rng.uniform(30, 90, 365)
    pressure = rng.normal(1013, 8, 365)

    temperature = (
        base_temp
        + amplitude * seasonal
        + trend * days / 365
        + rng.normal(0, noise, 365)
    )

    anomaly_indices = rng.choice(365, size=12, replace=False)
    temperature[anomaly_indices] += rng.choice(
        [-1, 1], size=12
    ) * rng.uniform(5, 10, 12)

    data = pd.DataFrame({
        "day": days,
        "seasonal_sin": seasonal,
        "seasonal_cos": seasonal_cos,
        "humidity": humidity,
        "pressure": pressure,
        "temperature": temperature
    })

    data.to_csv(directory / filename, index=False)

    print(f"Создан файл: {filename} ({len(data)} записей)")


train_datasets = [
    ("train_1.csv", 12, 15, 0.5, 2.0, 1),
    ("train_2.csv", 14, 13, 0.3, 2.5, 2),
    ("train_3.csv", 10, 17, 0.7, 2.0, 3)
]

test_datasets = [
    ("test_1.csv", 13, 14, 0.4, 2.2, 4),
    ("test_2.csv", 11, 16, 0.6, 2.5, 5)
]

for filename, base, amplitude, trend, noise, seed in train_datasets:
    create_dataset(
        filename, TRAIN_DIR, base, amplitude, trend, noise, seed
    )

for filename, base, amplitude, trend, noise, seed in test_datasets:
    create_dataset(
        filename, TEST_DIR, base, amplitude, trend, noise, seed
    )

print("\nГенерация данных завершена.")
