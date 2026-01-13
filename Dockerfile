FROM python:3.11-slim

# Instalacja tkinter i zależności systemowych
RUN apt-get update && apt-get install -y \
    python3-tk \
    && rm -rf /var/lib/apt/lists/*

# Ustawienie katalogu roboczego
WORKDIR /app

# Instalacja zależności Python
RUN pip install --no-cache-dir joblib scikit-learn

# Kopiowanie plików aplikacji
COPY ai_detector_app.py .
COPY model_pl.pkl .
COPY vectorizer_pl.pkl .

# Uruchomienie aplikacji
CMD ["python", "ai_detector_app.py"]
