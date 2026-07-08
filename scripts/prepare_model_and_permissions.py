import os
from dotenv import load_dotenv
import shutil
import sys
from pathlib import Path
from huggingface_hub import snapshot_download, interpreter_login
from google.cloud import storage
from google.cloud.storage import transfer_manager
from google.cloud import resourcemanager_v3
from google.iam.v1 import policy_pb2
from tqdm.auto import tqdm
import time


def transfer_model(
    model_id: str,
    bucket_name: str,
    location: str,
    artifact_path: str = "",
    exclude_patterns: list | None = None,
    chunk_size: int = 32 * 1024 * 1024,  # 32 MiB Chunks
    workers: int = 8,
) -> str:
    """Downloads an LLM snapshot from HuggingFace and moves it to GCS using multi-threaded uploads."""
    exclude_patterns = exclude_patterns or [
        "*.bin",
        "*.pth",
        "*.gguf",
        ".gitattributes",
    ]
    artifact_path = artifact_path or model_id.split("/")[-1]
    local_dir = Path(f"tmp/{model_id.replace('/', '--')}")

    # Activate high-speed native download logic
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    try:
        print(f"📥 Downloading {model_id} from Hugging Face...")
        snapshot_download(
            repo_id=model_id,
            local_dir=str(local_dir),
            ignore_patterns=exclude_patterns,
        )

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        if not bucket.exists():
            print(f"📦 Creating storage bucket: {bucket_name}...")
            bucket = client.create_bucket(bucket_name, location=location)

        files = [f for f in local_dir.rglob("*") if f.is_file()]
        total_size = sum(f.stat().st_size for f in files) / (1024**3)
        print(f"☁️ Uploading {len(files)} files ({total_size:.2f} GB) to GCS bucket...")

        for file_path in tqdm(files, desc="Syncing Files", unit="file"):
            blob_name = f"{artifact_path}/{file_path.relative_to(local_dir)}"
            blob = bucket.blob(blob_name)

            if file_path.stat().st_size > chunk_size:
                transfer_manager.upload_chunks_concurrently(
                    str(file_path), blob, chunk_size=chunk_size, max_workers=workers
                )
            else:
                blob.upload_from_filename(str(file_path))

        gcs_path = f"gs://{bucket_name}/{artifact_path}"
        print(f"✅ Success! Model available at: {gcs_path}")
        return gcs_path

    finally:
        if local_dir.exists():
            shutil.rmtree(local_dir)


def configure_service_account_permissions(
    project_id: str,
    service_account_email: str,
):
    print(
        f"🔑 Granting roles/storage.objectViewer on project '{project_id}' to {service_account_email}"
    )
    try:
        # Initialize the Projects Client
        client = resourcemanager_v3.ProjectsClient()
        project_path = f"projects/{project_id}"

        # 1. Retrieve current project IAM policy
        policy = client.get_iam_policy(resource=project_path)

        role = "roles/storage.objectViewer"

        # 2. Append member to the roles/storage.objectViewer binding if found
        found = False
        found = any(
            f"serviceAccount:{service_account_email}" in binding.members
            for binding in policy.bindings
            if binding.role == role
        )

        if found:
            print(f"👋 Already has {role}")
            return
        else:
            new_binding = policy_pb2.Binding(
                role=role, members=[f"serviceAccount:{service_account_email}"]
            )
            policy.bindings.append(new_binding)

        # 3. Write back updated policy
        client.set_iam_policy(request={"resource": project_path, "policy": policy})
        print(
            "✅ Storage Object Viewer permission successfully granted on the project level via SDK."
        )
        print("Waiting 30 seconds for IAM propagation...")
        time.sleep(30)
    except Exception as e:
        print(f"⚠️ Warning: Failed to grant project-level permissions via SDK: {e}")


if __name__ == "__main__":
    load_dotenv()

    # Read variables from environment with defaults or error if not set
    env_project_id = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get(
        "GCP_PROJECT_ID"
    )
    env_hf_model_id = os.environ.get("HF_MODEL_REPO") or os.environ.get("HF_MODEL_ID")
    env_bucket_name = os.environ.get("GOOGLE_CLOUD_STORAGE_BUCKET")
    env_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
    env_artifact_path = os.environ.get("ARTIFACT_PATH", "")
    env_service_account_email = os.environ.get("SERVICE_ACCOUNT_EMAIL")

    if not env_hf_model_id:
        print(
            "❌ Error: MODEL_ID / HF_MODEL_REPO / HF_MODEL_ID not found in .env or environment."
        )
        sys.exit(1)
    if not env_bucket_name:
        print("❌ Error: GOOGLE_CLOUD_STORAGE_BUCKET not found in .env or environment.")
        sys.exit(1)
    if not env_location:
        print("❌ Error: GOOGLE_CLOUD_LOCATION not found in .env or environment.")
        sys.exit(1)

    print("==========================================")
    print("🚀 Running copy_model and permissions configuration pipeline:")
    print(f"   • Model ID:      {env_hf_model_id}")
    print(f"   • Bucket Name:   {env_bucket_name}")
    print(f"   • Location:      {env_location}")
    print(
        f"   • Artifact Path: {env_artifact_path or '(default: ' + env_hf_model_id.split('/')[-1] + ')'}"
    )
    if env_service_account_email:
        print(f"   • Service Account: {env_service_account_email}")
    print("==========================================")

    transfer_model(
        model_id=env_hf_model_id,
        bucket_name=env_bucket_name,
        location=env_location,
        artifact_path=env_artifact_path,
    )

    if env_service_account_email and env_project_id:
        configure_service_account_permissions(
            project_id=env_project_id,
            service_account_email=env_service_account_email,
        )
