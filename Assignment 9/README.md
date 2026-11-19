# Assignment 9 SageMaker lab guide

Run this assignment in **AWS SageMaker AI in Asia Pacific (Mumbai), ap-south-1**. Your Windows machine is for the browser, local source files, and screenshots. Use a SageMaker Notebook Instance or an existing SageMaker Studio JupyterLab space with the lab execution role. The notebook follows the assignment’s SDK v2 pattern with the explicitly selected scikit-learn 1.9-0 AWS container. The example uses ml.m5.large for the two training jobs and the single real-time hosting instance.

## 1 Check quotas and costs

1. In the AWS console, choose Mumbai. In **Service Quotas → Amazon SageMaker AI**, verify at least one eligible ml.m5.large instance for **training job usage** and at least one for **endpoint usage**. These are separate quotas. If starting a notebook instance, also check ml.t3.medium notebook usage.
2. Open the [SageMaker AI pricing page](https://aws.amazon.com/sagemaker/ai/pricing/) and check Mumbai prices for training, real-time inference and any notebook compute you plan to use. In **Billing and Cost Management → Budgets**, set a small actual-spend alert if you have permission. A budget alert is a notification, so delete the lab endpoint promptly after the tests.
3. Create the notebook only once you're ready to run the lab. If a quota shows zero or a permission error appears, save the exact error and resolve it before provisioning additional resources.

## 2 Create the private S3 bucket and SageMaker role

1. In **S3 → Create bucket**, choose a globally unique name such as `ty-aids-sagemaker-19-<unique-suffix>` in Mumbai. Keep **Block all public access** enabled and choose **SSE-S3** default encryption.
2. In **IAM → Roles → Create role**, choose **AWS service → SageMaker** and create `SageMakerAssignmentRole` using the SageMaker trust relationship. The handout specifies the AWS-managed `AmazonSageMakerFullAccess` policy as its baseline. Add the inline policy below. The inline policy targets the dedicated lab bucket. The IAM identity creating the notebook needs permission to pass the execution role to SageMaker.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetBucketLocation", "s3:ListBucket"],
      "Resource": "arn:aws:s3:::ty-aids-sagemaker-19-k7m4"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
      "Resource": "arn:aws:s3:::ty-aids-sagemaker-19-k7m4/*"
    }
  ]
}
```

3. In **SageMaker AI → Notebook instances → Create notebook instance**, name it `assignment9-notebook`, use `ml.t3.medium` if available, and select the existing `SageMakerAssignmentRole`. Wait for **InService**, then choose **Open JupyterLab**. A pre-existing Studio space may be reused if it runs under the configured role. Use the Python 3.10–3.12 kernel.
4. Upload `assignment9.ipynb` and `train.py` into the same JupyterLab folder. Open the notebook, run Section 1, restart the kernel, then run Section 2 with the bucket name already filled in. The expected split sizes are 455 training and 114 test rows.

**Screenshot 01** — S3 Objects view showing `train/train.csv` and `test/test.csv` under the same run prefix. Use one capture per folder if needed. Capture the bucket's Block Public Access and default encryption settings for the security evidence if they fit separately.

## 3 Run both training jobs and collect results

Run notebook Section 3. It compares **100 trees / max depth 4** and **200 trees / max depth 8**, on the same stratified split. It prints the five required holdout metrics, malignant recall, training and billable seconds, and the confusion matrix of the selected run. It uses malignant recall to choose the best run, with ROC-AUC as the tie-breaker. With labels ordered 0 and 1, the row **Actual malignant** and column **Predicted benign** shows the missed malignant cases.

- **Screenshot 02a** — SageMaker AI **Training → Training jobs** showing both jobs as **Completed**.
- **Screenshot 02b** — Training job details and/or CloudWatch training log showing actual metrics and duration. Record both jobs' training time and billable seconds from the details or notebook table.
- **Screenshot 03** — Notebook comparison table and confusion matrix. The notebook also writes `evidence/training-results.json`.
- **Optional** — S3 `model.tar.gz` object or the output artifact path in the training job details.

## 4 Configure Lambda and the REST API before endpoint hosting

1. In **Lambda → Create function → Author from scratch**, name it `lab9-predict`. Choose **Python 3.12** and a dedicated execution role with basic CloudWatch logging permissions. Paste `lambda_function.py` into the editor and choose **Deploy**.
2. Under **Configuration → Environment variables**, set `ENDPOINT_NAME=lab9-breast-cancer-rf`. In **General configuration**, set a **20-second timeout**. In **Permissions**, open the function's execution role and add this scoped inline policy, replacing `ACCOUNT_ID`.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "sagemaker:InvokeEndpoint",
    "Resource": "arn:aws:sagemaker:ap-south-1:ACCOUNT_ID:endpoint/lab9-breast-cancer-rf"
  }]
}
```

3. In **API Gateway → Create API → REST API → Build**, create a Regional REST API named `lab9-sagemaker-api`. Under the root, create the **predict** resource. Add a **POST** method with **Lambda function** as the integration and **Lambda proxy integration** enabled. Select `lab9-predict` in Mumbai. Allow the console to grant API Gateway permission to invoke the Lambda, if prompted.
4. Under the POST method's **Method request**, set **Authorization** to `AWS_IAM`. Deploy it to a new **prod** stage after saving the method. Under **Stages → prod**, set throttling to **5 requests per second** with a **burst limit of 10**.
5. Copy the stage Invoke URL. Add the policy below to **SageMakerAssignmentRole** (or the actual notebook execution role if reusing Studio). Replace `API_ID` and `ACCOUNT_ID`. This is the caller permission for the notebook, separate from Lambda's SageMaker invocation permission.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "execute-api:Invoke",
    "Resource": "arn:aws:execute-api:ap-south-1:ACCOUNT_ID:API_ID/prod/POST/predict"
  }]
}
```

**Optional screenshot** — `prod` stage with `POST /predict` and the method showing AWS_IAM. The notebook signs requests using its existing AWS role. Keep credentials, authorization headers, and console login details out of screenshots.

## 5 Deploy and test SageMaker and the deployed API

1. Run notebook Section 4 once. When the deployment returns, open **SageMaker AI → Inference → Endpoints → lab9-breast-cancer-rf**. Confirm **InService** and capture it. The notebook compares five direct endpoint predictions with their actual labels.
2. In notebook Section 5, paste the stage Invoke URL followed by `/predict` into `API_URL`. Run the cell. It sends one valid 30-feature request and one invalid 3-feature request. Expect **HTTP 200** with `label` and `prediction`, and **HTTP 400** with the validation message. The signed HTTPS call exercises the deployed stage.
3. If the notebook shows 403, check `prod`, `POST /predict`, method deployment, and the route-specific caller policy. If it shows 502, review the Lambda log in CloudWatch and check the endpoint name, status and the Lambda role.

- **Screenshot 04** — SageMaker endpoint details showing **InService**.
- **Screenshot 05** — Notebook's direct inference output with **Predicted** and **Actual**.
- **Screenshot 06** — Notebook showing the deployed `POST /prod/predict` returning **200** and **400**.

## 6 Capture CloudWatch metrics and create the alarm

1. In Mumbai, open **CloudWatch → Metrics → All metrics → AWS/SageMaker**. Filter for your endpoint and choose its **EndpointName, VariantName** metrics. After invocation, allow several minutes for datapoints to appear.
2. Graph `Invocations`, `ModelLatency`, `OverheadLatency`, `Invocation4XXErrors`, and `Invocation5XXErrors`. Use **Average** for the latency metrics and **Sum** for invocation and error counts. Record both latency values with their displayed units (normally microseconds). The Lambda rejects the invalid test before SageMaker sees it, so that HTTP 400 does not increase the SageMaker endpoint's error count. Use the API result to demonstrate validation.
3. In **CloudWatch → Alarms → Create alarm**, select the endpoint variant's `Invocation5XXErrors`. Use **Sum**, a **1-minute period**, static threshold **≥ 1**, and treat missing data as **not breaching**. Name it `lab9-sagemaker-5xx`. A normal run can leave this alarm OK. Review the log groups `/aws/sagemaker/TrainingJobs` and `/aws/sagemaker/Endpoints/lab9-breast-cancer-rf`.

- **Screenshot 07a** — CloudWatch graph and legend covering both latency metrics, invocations, and errors. Split into two captures if the units or legend are hard to read.
- **Screenshot 07b** — CloudWatch 5XX alarm showing its metric and threshold.

## 7 Prove cleanup

1. In **SageMaker AI → Endpoints**, delete `lab9-breast-cancer-rf`. Refresh until it is absent, then delete its matching endpoint configuration and model entry.
2. In **API Gateway → APIs**, delete `lab9-sagemaker-api`, then refresh until it is absent. Delete `lab9-predict` and the lab alarm once the evidence is saved.
3. Download the completed notebook with outputs and the JSON files under its `evidence/` directory. Store them locally under Assignment 9. Stop the notebook instance or JupyterLab space. Delete the lab notebook and its storage later if no longer needed. Retain the S3 model artifact until the submission evidence has been checked. If you remove any S3 objects, limit deletion to this lab's bucket or prefix.

- **Screenshot 08a** — Refreshed SageMaker Endpoints list with the lab endpoint absent.
- **Screenshot 08b** — Refreshed API Gateway APIs list with the lab API absent.
- **Optional** — Notebook instance **Stopped**.

Save screenshots in the local `Assignment 9/screenshots` folder with those numbers. Keep evidence from your own AWS run for the report and write the conclusion by hand after printing.

## Official references

- [Create a SageMaker AI notebook instance](https://docs.aws.amazon.com/sagemaker/latest/dg/gs-setup-working-env.html)
- [SageMaker AI execution roles](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html)
- [SageMaker AI container support policy](https://docs.aws.amazon.com/sagemaker/latest/dg/pre-built-containers-support-policy.html)
- [API Gateway REST Lambda proxy integration](https://docs.aws.amazon.com/apigateway/latest/developerguide/api-gateway-create-api-as-simple-proxy-for-lambda.html)
- [SageMaker AI metrics in CloudWatch](https://docs.aws.amazon.com/sagemaker/latest/dg/monitoring-cloudwatch.html)
- [Delete SageMaker real-time endpoint resources](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-delete-resources.html)
