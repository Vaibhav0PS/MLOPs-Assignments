# Assignment 6 Containerize an Iris Model

Start Docker Desktop with the Linux engine. From the MLOPs Assignments workspace root in PowerShell:

```powershell
docker build --progress=plain -t iris-ml-model ".\Assignment 6"
docker image ls iris-ml-model
docker run --rm iris-ml-model
docker run --rm iris-ml-model 6.3 3.3 6.0 2.5
```

The default input is 5.1, 3.5, 1.4, 0.2 centimetres. Supply four measurements in order to test another specimen. The command exits after printing the species.

To see a running container and execute the predictor inside it:

```powershell
docker run -d --name iris-ml-model-check --entrypoint python iris-ml-model -c "import time; time.sleep(120)"
docker ps --filter "name=iris-ml-model-check"
docker exec iris-ml-model-check python app.py
docker rm -f iris-ml-model-check
```

The Docker build installs the pinned dependencies, trains the model, prints held-out accuracy and the classification report, and copies the saved model into the runtime stage. Only load model artifacts produced by this trusted build or training script.

For host-only training and prediction, enter the Assignment 6 directory and run `python -m pip install -r requirements.txt`, `python train_model.py`, and `python app.py`.
