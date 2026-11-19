import base64
import json
import logging
import math
import os

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)
runtime = boto3.client(
    "sagemaker-runtime",
    config=Config(connect_timeout=3, read_timeout=10, retries={"total_max_attempts": 1}),
)
ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]
LABELS = {0: "malignant", 1: "benign"}


def reply(status, result):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(result),
    }


def lambda_handler(event, context):
    try:
        body = event.get("body") or ""
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body, validate=True)
        parsed = json.loads(body)
        features = parsed["features"]
        if not isinstance(features, list) or len(features) != 30:
            raise ValueError("Invalid feature shape")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in features):
            raise ValueError("Invalid feature value")
    except (ValueError, TypeError, KeyError, OverflowError):
        return reply(400, {"error": "Expected a features array of 30 finite numbers."})

    try:
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="text/csv",
            Accept="application/json",
            Body=",".join(str(value) for value in features).encode("ascii"),
        )
        with response["Body"] as stream:
            result = json.loads(stream.read())
        if not isinstance(result, list) or len(result) != 1 or type(result[0]) is not int:
            raise ValueError("Unexpected model output shape")
        label = result[0]
        return reply(200, {"label": label, "prediction": LABELS[label]})
    except (BotoCoreError, ClientError, KeyError, ValueError):
        logger.exception("SageMaker inference failed")
        return reply(502, {"error": "Inference is temporarily unavailable."})
