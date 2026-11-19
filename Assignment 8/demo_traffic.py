import json
from datetime import datetime, timezone
from http.client import RemoteDisconnected
from math import isfinite
from pathlib import Path
from time import monotonic, sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "http://127.0.0.1:8008"
PROMETHEUS = "http://127.0.0.1:9098"
GRAFANA = "http://127.0.0.1:33080"
PROJECT = Path(__file__).resolve().parent
COUNTERS = {
    "requests": "ml_prediction_requests_total",
    "errors": "ml_prediction_errors_total",
    "successes": "ml_predictions_total",
    "latency_observations": "ml_prediction_latency_seconds_count",
}
MEASUREMENTS = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}
EXPECTED_DELTA = {"requests": 30, "errors": 6, "successes": 24, "latency_observations": 30}


def fetch(url, payload=None):
    request = Request(url)
    if payload is not None:
        request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=4) as response:
            return response.status, json.load(response)
    except HTTPError as response:
        with response:
            body = json.load(response) if response.headers.get_content_type() == "application/json" else {}
            return response.code, body


def query(expression, timestamp):
    params = urlencode({"query": expression, "time": timestamp})
    status, response = fetch(f"{PROMETHEUS}/api/v1/query?{params}")
    if status != 200 or response["status"] != "success":
        raise RuntimeError(f"Prometheus query failed: {expression}")
    results = response["data"]["result"]
    return float(results[0]["value"][1]) if len(results) == 1 else None


def counters(timestamp):
    return {key: query(f"sum({metric})", timestamp) for key, metric in COUNTERS.items()}


def wait_until(check, timeout, description):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except (URLError, TimeoutError, RemoteDisconnected):
            pass
        sleep(1)
    raise RuntimeError(f"Timed out waiting for {description}")


def ready():
    health_status, health = fetch(f"{API}/health")
    grafana_status, _ = fetch(f"{GRAFANA}/api/dashboards/uid/iris-serving")
    return health_status == 200 and health["model_loaded"] and grafana_status == 200 and (
        query('min(up{job="ml_api"})', time()) == 1
    )


def stamp(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def main():
    wait_until(ready, 120, "FastAPI, Prometheus and the provisioned Grafana dashboard")
    print("FastAPI model loaded | Prometheus target UP | Grafana dashboard provisioned")
    _, model = fetch(f"{API}/model-info")
    print(f'{model["model_type"]} {model["model_version"]} | Held-out accuracy: {model["test_accuracy"]:.4f}')
    print("Collecting an idle baseline for 15 seconds.")
    sleep(15)
    started_at = time()
    baseline = counters(started_at)
    if any(value is None for value in baseline.values()):
        raise RuntimeError("A baseline counter is missing.")
    print(f"Traffic started at {stamp(started_at)}")

    for attempt in range(1, EXPECTED_DELTA["requests"] + 1):
        invalid = attempt % 5 == 0
        payload = {**MEASUREMENTS, "sepal_length": -1.0} if invalid else MEASUREMENTS
        status, response = fetch(f"{API}/predict", payload)
        expected = 422 if invalid else 200
        if status != expected or (not invalid and response["predicted_species"] != "setosa"):
            raise RuntimeError(f"Unexpected response to request {attempt}: HTTP {status} {response}")
        print(f'{attempt:02d} HTTP {status} | {"invalid input" if invalid else response["predicted_species"]}')
        if attempt < EXPECTED_DELTA["requests"]:
            sleep(1.2)

    def verify_scrape():
        measured_at = time()
        latest = counters(measured_at)
        if any(value is None for value in latest.values()):
            return None
        delta = {key: int(latest[key] - baseline[key]) for key in COUNTERS}
        return (measured_at, delta, latest) if delta == EXPECTED_DELTA else None

    measured_at, delta, latest = wait_until(verify_scrape, 20, "expected Prometheus counter deltas")
    dashboard = json.loads((PROJECT / "grafana/dashboards/iris-serving.json").read_text(encoding="utf-8-sig"))
    panel_values = {
        panel["title"]: query(panel["targets"][0]["expr"], measured_at) for panel in dashboard["panels"]
    }
    for panel, value in panel_values.items():
        if value is None or not isfinite(value):
            raise RuntimeError(f"Missing Grafana data for {panel}")
    if panel_values["Service availability"] != 1:
        raise RuntimeError("The Prometheus target went down during the test.")
    print(f"Verified by Prometheus at {stamp(measured_at)}")
    print(f'Counter deltas: requests={delta["requests"]}, successes={delta["successes"]}, '
          f'errors={delta["errors"]}, histogram observations={delta["latency_observations"]}')
    for panel, value in panel_values.items():
        print(f"{panel}: {value:.4g}")
    report = {
        "baseline": baseline, "latest": latest, "delta": delta, "panels": panel_values, "model": model,
        "traffic_started_at": started_at, "verified_at": measured_at,
        "traffic_started_utc": stamp(started_at), "verified_utc": stamp(measured_at),
    }
    evidence = PROJECT / "screenshots"
    evidence.mkdir(exist_ok=True)
    (evidence / "monitoring-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
