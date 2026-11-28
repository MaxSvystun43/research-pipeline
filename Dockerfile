FROM python:3.12-slim

WORKDIR /app

# Залежності (точні версії)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код і дані
COPY . .

# Повний pipeline: експеримент -> MLflow -> аналіз -> графіки
CMD ["python", "run_pipeline.py"]
