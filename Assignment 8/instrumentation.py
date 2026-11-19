from time import perf_counter

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("ml_prediction_requests_total", "POST /predict requests received")
ERRORS = Counter("ml_prediction_errors_total", "POST /predict requests that failed")
PREDICTIONS = Counter("ml_predictions_total", "Predictions returned successfully")
LATENCY = Histogram(
    "ml_prediction_latency_seconds", "End-to-end POST /predict duration in seconds",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)


def instrument(app: FastAPI) -> None:
    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.middleware("http")
    async def track_prediction(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/predict":
            return await call_next(request)
        REQUESTS.inc()
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            LATENCY.observe(perf_counter() - started)
            if status == 200:
                PREDICTIONS.inc()
            elif status >= 400:
                ERRORS.inc()
