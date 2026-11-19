# Assignment 5 Iris Classification API

Run these commands from this folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for Swagger UI. The endpoints are GET /, GET /health, GET /model-info and POST /predict. ReDoc is available at /redoc and the OpenAPI schema at /openapi.json.

Submit four numeric measurements in centimetres. Each must be greater than zero and at most 20.

```json
{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}
```

The response includes the species, numeric class, confidence, all class probabilities and model version. Invalid inputs return 422. Run train_model.py if model readiness returns 503. The model's confidence is a Random Forest probability estimate.

For a future container deployment, package the application, dependency pins and trusted model artifact in an image. The container should serve Uvicorn on its internal network interface. An AWS service such as ECS can route requests to it and use /health for readiness.
