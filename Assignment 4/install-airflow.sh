#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/assignment4"
source ./airflow.env
uv="$HOME/.local/bin/uv"
version=3.4.0
constraints="https://raw.githubusercontent.com/apache/airflow/constraints-${version}/constraints-3.13.txt"

"$uv" venv --python 3.13 .venv
"$uv" pip install --python .venv/bin/python --constraint "$constraints" "apache-airflow==$version"
.venv/bin/airflow version

