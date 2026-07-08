#!/usr/bin/env python3
# =====================================================================
# scripts/deploy_to_geap.py: Model Registration & Deployment (Robust)
# =====================================================================
"""Registers a custom vLLM container in Vertex AI Model Registry and deploys it to an Endpoint."""

import os
import sys
from dotenv import load_dotenv
from google.cloud import aiplatform


def upload_model(
    gcs_model_uri: str,
    model_id: str,
    serving_container_image_uri: str,
    service_account_email: str,
    machine_type: str = "ct6e-standard-8t",
    accelerator_count: int = 8,
) -> None:
    """Uploads a model to Agent Platform Model Registry and deploys it to an online endpoint.

    Args:
        gcs_model_uri: The Cloud Storage path containing model artifacts.
        model_id: Unique display name and identifier for the model.
        serving_container_image_uri: Artifact Registry URI for the vLLM container.
        service_account_email: Service account execution context.
        machine_type: Compute engine instance type (e.g., ct6e-standard-4t).
        accelerator_count: Number of accelerator chips/cores to attach.
        tensor_parallel_size: vLLM tensor parallel configuration size.
    """
    # Fix: vllm_args holds command parameters ONLY.
    # The entrypoint is specified exclusively in serving_container_command.
    vllm_args = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host=0.0.0.0",
        "--port=8080",
        f"--model={gcs_model_uri}",
        "--kv-cache-dtype=fp8",
        "--language-model-only",
        "--max-model-len=2048",
        "--max-num-seqs=256",
        "--max-num-batched-tokens=8192",
        "--gpu-memory-utilization=0.9",
        f"--tensor-parallel-size={accelerator_count}",  # TODO: decouple accelerator count from TP
    ]

    env_vars = {
        "VLLM_LOGGING_LEVEL": "DEBUG",
    }

    print(f"📦 Registering Model '{model_id}' in Agent Platform Model Registry...")
    models = None
    # models = aiplatform.Model.list(filter=f"display_name={model_id}")
    if models:
        model = models[0]
        print(f"Model already exists: {model.resource_name}")
    else:
        try:
            model = aiplatform.Model.upload(
                display_name=model_id,
                serving_container_image_uri=serving_container_image_uri,
                serving_container_args=vllm_args,
                serving_container_environment_variables=env_vars,
                serving_container_deployment_timeout=3600,
                serving_container_invoke_route_prefix="/*",
                serving_container_health_route="/health",
                serving_container_shared_memory_size_mb=64 * 1024,  # 64GB
            )
        except Exception as e:
            print(f"❌ Failed to upload model: {e}")
            raise

    if not isinstance(model, aiplatform.Model):
        raise TypeError(
            f"Expected aiplatform.Model from upload, but received {type(model).__name__} instead."
        )

    print(f"☁️ Provisioning dedicated endpoint for {model_id}...")
    endpoint = None
    try:
        endpoint = aiplatform.Endpoint.create(
            display_name=f"{model_id}_endpoint",
            dedicated_endpoint_enabled=True,
        )
    except Exception as e:
        print(f"❌ Dedicated endpoint creation failed: {e}")
        raise

    try:
        print(
            f"🚀 Deploying model to hardware {machine_type} (Accelerators: {accelerator_count}). This can take several minutes..."
        )
        model.deploy(
            endpoint=endpoint,
            machine_type=machine_type,
            service_account=service_account_email,
        )
        print(f"✅ Success! Model fully deployed to endpoint: {endpoint.resource_name}")

    except Exception as e:
        print(f"❌ Model deployment failed: {e}")
        raise


def validate_env_vars() -> dict:
    """Validates that all required environment variables are present.

    Returns:
        dict: Validated and sanitized environment variables.
    """
    required_vars = [
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "DOCKER_REPOSITORY",
        "DEVICE_TYPE",
        "HF_MODEL_REPO",
        "GOOGLE_CLOUD_STORAGE_BUCKET",
        "SERVICE_ACCOUNT_EMAIL",
    ]

    missing = [var for var in required_vars if not os.environ.get(var)]
    if missing:
        missing_vars = "\n".join(f"   - {v}" for v in missing)
        print(
            f"❌ Missing required environment variables in system configuration or .env file:\n{missing_vars}"
        )
        sys.exit(1)

    return {var: os.environ.get(var) for var in required_vars}


def main() -> None:
    load_dotenv()
    env = validate_env_vars()

    # 1. Parse details from validated environment variables
    project_id = env["GOOGLE_CLOUD_PROJECT"]
    region = env["GOOGLE_CLOUD_LOCATION"]
    docker_repo = env["DOCKER_REPOSITORY"]
    device_type = env["DEVICE_TYPE"]
    hf_model_repo = env["HF_MODEL_REPO"]
    bucket_name = env["GOOGLE_CLOUD_STORAGE_BUCKET"]
    sa_email = env["SERVICE_ACCOUNT_EMAIL"]

    # 2. Derive resource names
    model_id = hf_model_repo.split("/")[-1]
    gcs_model_uri = f"gs://{bucket_name}/{model_id}"
    serving_container_image_uri = (
        f"{region}-docker.pkg.dev/{project_id}/{docker_repo}/vllm-{device_type}"
    )

    # 3. Log deployment config
    print("==========================================")
    print("🚀 Preparing Vertex AI Deployment:")
    print(f"   • Project:          {project_id}")
    print(f"   • Location:         {region}")
    print(f"   • Container Image:  {serving_container_image_uri}")
    print(f"   • GCS Model Path:   {gcs_model_uri}")
    print(f"   • Service Account:  {sa_email}")
    print("==========================================")

    # 4. Initialize AI Platform with Project AND Location
    aiplatform.init(project=project_id, location=region)

    try:
        upload_model(
            gcs_model_uri=gcs_model_uri,
            model_id=model_id,
            serving_container_image_uri=serving_container_image_uri,
            service_account_email=sa_email,
        )
    except Exception as e:
        print(f"❌ Deployment pipeline encountered a fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
