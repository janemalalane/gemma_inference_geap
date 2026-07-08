# Gemma Deployment & Benchmarking on GEAP

This project provides the structure and templates for deploying Google's **Gemma** model on **Gemini Enterprise Agent Platform (GEAP) predictions** using a custom **vLLM** container and benchmarking its performance using **inference-perf**.

---

## Project Structure

```text
gemma-inference-geap/
├── README.md                         # This file (overview and guides)
├── pyproject.toml                    # UV Python dependencies (FastAPI, Google SDK, inference-perf)
├── Dockerfile                        # Custom container build recipe (vLLM + FastAPI Adapter)
├── entrypoint.sh                     # Container entrypoint script to launch vLLM and Adapter
│
├── config/
│   ├── vllm_config.json              # Optimization parameters for vLLM engine
│   └── geap_prediction_schema.json   # Contract schemas for GEAP input/output
│
├── scripts/
│   ├── prepare_model_and_permissions.py # Downloads model from HF, uploads to GCS, & configures IAM permissions
│   ├── deploy_to_geap.py             # Python script using Google Cloud SDK to deploy model/endpoint
│   └── run_benchmark.sh              # Runner for inference-perf benchmarking
│
├── tokenizers/
│   └── gemma-4-31B-it/               # Tokenizer config and vocabulary files for inference-perf
│
└── benchmarks/
    ├── config.yaml                   # inference-perf traffic and protocol configurations
    ├── prompts.jsonl                 # Dataset of representative prompts for load testing
    └── results/                      # Saved reports, latencies, and visualization metrics
```

---

## Setup & Workflow

### 1. Prerequisite Packages
Install project dependencies with [uv](https://github.com/astral-sh/uv):
```bash
uv sync
```

### 2. Configure Local Settings
- Add your cloud settings and model details in a local `.env` file (copied from `.env.example`).
- Customize vLLM runtime settings in `config/vllm_config.json`.
- Add your benchmarking dataset/prompts to `benchmarks/prompts.jsonl`.
- Define performance evaluation strategies in `benchmarks/config.yaml`.

### 3. Upload Model & Set Permissions
Download the Gemma model weights from Hugging Face, upload them to your Google Cloud Storage bucket, and automatically grant the necessary IAM storage reader permissions to your deployment service account:
```bash
uv run scripts/prepare_model_and_permissions.py
```

### 4. Build & Push Custom Container (Prerequisite)
As a prerequisite, build and push your custom container image using the provided `Dockerfile` and `entrypoint.sh` to Google Cloud Artifact Registry. Follow the official instructions in the [Google Cloud Custom Container Preparation Guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/open-models/deploy-custom-vllm#prepare_container_build_files).

> [!NOTE]
> Once the container is successfully built and pushed, ensure you update the `DOCKER_REPOSITORY` and `DEVICE_TYPE` variables in your local `.env` file to match.

### 5. Deploy to GEAP / Vertex AI Endpoint
Update variables in `scripts/deploy_to_geap.py` and run:
```bash
uv run scripts/deploy_to_geap.py
```
Upon successful deployment, the script will create a dedicated online endpoint and output the **Endpoint ID** and **Endpoint URL**.

### 6. Benchmark the Endpoint
Before running the benchmarks, retrieve the **Endpoint ID** and **GCP Region** from the deployment output in Step 5, update the `base_url` variable in `benchmarks/config.example.yaml` and change it to `benchmarks/config.yaml`.

Once configured, launch the performance runner:
```bash
bash scripts/run_benchmark.sh
```

---

*Note: Implementation skeletons are fully documented inside their respective source files. Fill in specific cloud properties (GCP Project ID, Region, Registry URL, Endpoint ID) to complete the setup.*
