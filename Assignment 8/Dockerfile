FROM python:3.13-slim AS dependencies
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

FROM dependencies AS trainer
COPY train_model.py .
RUN python train_model.py

FROM dependencies AS runtime
COPY --from=trainer /app/artifacts/iris_model.joblib ./artifacts/iris_model.joblib
COPY main.py train_model.py instrumentation.py ./
USER 10001:10001
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
