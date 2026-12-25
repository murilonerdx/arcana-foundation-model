"""Upload the ARCANA LoRA adapters from Google Drive to the PRIVATE Hugging Face repos. Run on Colab only.

Prereq (owner, once): create a *write* token at https://huggingface.co/settings/tokens and save it in Colab
Secrets (key icon in the left bar) as HF_TOKEN, with notebook access on. The token is never printed or stored.

Colab cell:
    from google.colab import drive; drive.mount('/content/drive')
    !pip -q install -U huggingface_hub
    !python /content/arcana/scripts/hf_upload.py          # or paste this file into a cell
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

ORG = os.environ.get("HF_ORG", "arcana-foundation")
MODELS = Path(os.environ.get("ARCANA_MODELS", "/content/drive/MyDrive/ASTARON_NEXUS/10_MODELS"))
CARDS = Path(__file__).resolve().parent.parent / "hf"   # model cards committed in the repo (optional)

# HF repo name -> training run folder on Drive
REPOS = {
    "arcana-8b-v3-sft-lora": "arcana-8b-v3-sft-lora-r64",   # research mode (with sources)
    "arcana-8b-v2-cpt-lora": "arcana-8b-v2-cpt-lora-r64",   # closed-book mode
}
ALLOW = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja"]


def token() -> str:
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except ImportError:
        return os.environ["HF_TOKEN"]


def main():
    api = HfApi(token=token())
    for repo, run in REPOS.items():
        rid = f"{ORG}/{repo}"
        src = MODELS / run / "lora"
        assert (src / "adapter_model.safetensors").exists(), f"missing adapter in {src}"
        api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
        assert api.model_info(rid).private, f"{rid} is not private - aborting"
        api.upload_folder(repo_id=rid, folder_path=str(src), allow_patterns=ALLOW,
                          commit_message=f"Upload LoRA adapter from run {run}")
        card = CARDS / repo / "README.md"
        if card.exists():
            api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=rid,
                            commit_message="Update model card")
        print("uploaded", rid, "<-", src)


if __name__ == "__main__":
    main()
