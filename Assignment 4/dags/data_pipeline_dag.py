"""Daily CSV extraction, validation, processing, reporting, and notification."""
import csv
import json
import os
from hashlib import sha256
from pathlib import Path

import pendulum
from airflow.sdk import dag, get_current_context, task

FIELDS = ("record_id", "product", "quantity")
SAMPLE_ROWS = (
    ("1", "Notebook", "3"), ("2", "Pen", ""), ("3", "Folder", "-2"),
    ("4", "", "1"), ("5", "Pencil", "5"), ("6", "Marker", "2"),
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract_data(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "extracted.csv"
    write_csv(path, [dict(zip(FIELDS, row)) for row in SAMPLE_ROWS])
    print(f"Extracted {len(SAMPLE_ROWS)} records to {path}")
    return path


def row_status(row):
    if any(not (row.get(field) or "").strip() for field in FIELDS):
        return "missing"
    try:
        record_id = int(row["record_id"])
        quantity = int(row["quantity"])
    except ValueError:
        return "invalid"
    return "accepted" if record_id > 0 and quantity >= 0 else "invalid"


def validate_data(path):
    rows = read_csv(path)
    statuses = [row_status(row) for row in rows]
    stats = {
        "records_extracted": len(rows),
        "rows_with_missing_values": statuses.count("missing"),
        "missing_values_by_column": {
            field: sum(not (row.get(field) or "").strip() for row in rows)
            for field in FIELDS
        },
        "invalid_records": statuses.count("invalid"),
        "valid_records": statuses.count("accepted"),
    }
    write_json(path.with_name("validation.json"), stats)
    print(json.dumps(stats, indent=2))
    return path


def process_data(path):
    cleaned = [
        {"record_id": int(row["record_id"]), "product": row["product"].strip().lower(),
         "quantity": int(row["quantity"])}
        for row in read_csv(path)
        if row_status(row) == "accepted"
    ]
    output = path.with_name("processed.csv")
    write_csv(output, cleaned)
    print(f"Processed {len(cleaned)} records into {output}")
    return output


def generate_report(path):
    stats = read_json(path.with_name("validation.json"))
    processed = read_csv(path)
    if len(processed) != stats["valid_records"]:
        raise ValueError("The processed row count differs from the validated row count.")
    summary = {
        **stats,
        "missing_values_identified": sum(stats["missing_values_by_column"].values()),
        "records_processed": len(processed),
        "processing_status": "completed",
    }
    output = path.with_name("report.json")
    write_json(output, summary)
    print(json.dumps(summary, indent=2))
    return output


def notify_success(path):
    summary = read_json(path)
    print(f"SUCCESS: {summary['records_processed']} records processed. Report: {path}")


@dag(
    dag_id="data_pipeline_dag",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "assignment-4"],
)
def data_pipeline():
    @task
    def extract():
        context = get_current_context()
        run_id = context["dag_run"].run_id
        run_dir = sha256(run_id.encode()).hexdigest()[:20]
        home = Path(os.environ["AIRFLOW_HOME"]).expanduser()
        print(f"Airflow run ID: {run_id}")
        return str(extract_data(home / "work" / run_dir))

    @task
    def validate(extracted_path: str):
        return str(validate_data(Path(extracted_path)))

    @task
    def process(validated_path: str):
        return str(process_data(Path(validated_path)))

    @task
    def report(processed_path: str):
        return str(generate_report(Path(processed_path)))

    @task
    def notify(report_path: str):
        notify_success(Path(report_path))

    notify(report(process(validate(extract()))))


data_pipeline_dag = data_pipeline()

