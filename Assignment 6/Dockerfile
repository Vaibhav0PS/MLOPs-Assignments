FROM python:3.13-slim AS dependencies
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

FROM dependencies AS trainer
COPY train_model.py .
RUN python train_model.py

FROM dependencies AS runtime
COPY --from=trainer /app/model.joblib ./model.joblib
COPY app.py .
USER 10001:10001
ENTRYPOINT ["python", "app.py"]
