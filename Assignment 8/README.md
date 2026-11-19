# Assignment 8 Iris Model Monitoring

Run this lab locally with Docker Desktop and Docker Compose. From the MLOPs Assignments workspace in PowerShell:

```powershell
docker compose -f ".\Assignment 8\compose.yaml" up -d --build
python ".\Assignment 8\demo_traffic.py"
docker compose -f ".\Assignment 8\compose.yaml" stop
```

Before stopping the stack, open FastAPI at http://127.0.0.1:8008/docs, Prometheus target health at http://127.0.0.1:9098/targets, and Grafana at http://127.0.0.1:33080/d/iris-serving/iris-model-serving. The Grafana dashboard is provisioned as a read-only anonymous viewer for this localhost lab. The Compose ports bind to 127.0.0.1.

The image trains the Assignment 5 Iris Random Forest during its build. To obtain a separate portable model file, run `python train_model.py` from this project folder with the listed Python dependencies.

The traffic script sends 30 POST requests at 1.2-second intervals. It expects 24 HTTP 200 responses and six HTTP 422 responses, then verifies the exact Prometheus counter deltas. Grafana averages and histograms cover one-minute windows. CPU and memory refer to the API process. The Prometheus volume retains time series after the stack is stopped.
