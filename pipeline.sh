
#!/bin/bash

set -e

cd "$(dirname "$0")"

PYTHON="./venv/bin/python"

echo ""
echo "ЭТАП 1: Создание данных"
$PYTHON data_creation.py

echo ""
echo "ЭТАП 2: Предобработка данных"
$PYTHON model_preprocessing.py

echo ""
echo "ЭТАП 3: Обучение модели"
$PYTHON model_preparation.py

echo ""
echo "ЭТАП 4: Тестирование модели"
$PYTHON model_testing.py

echo ""
echo "ЗАВЕРШЕНИЕ"

