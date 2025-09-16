FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*
COPY app/requirements.txt /app/app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY . /app
ENV MODEL_PATH=app/model/models/baseline_sklearn.joblib HOST=0.0.0.0 PORT=5000
EXPOSE 5000
CMD ["python","app/main.py"]
