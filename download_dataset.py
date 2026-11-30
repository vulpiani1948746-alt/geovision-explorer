"""Scarica solo il campione di MMS-VPR da Hugging Face in data/mms_vpr."""
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Yiwei-Ou/MMS-VPR",
    repo_type="dataset",
    allow_patterns=["Sample dataset/**"],
    local_dir="data/mms_vpr",
)
print("Dataset scaricato in data/mms_vpr")
