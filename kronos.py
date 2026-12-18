from huggingface_hub import snapshot_download

model_root = snapshot_download(
    repo_id="abdelrahman964/kronos-finetuning",
    allow_patterns=["models/**", "weights_manifest.json", "checksums.sha256"],
)
print(model_root)
