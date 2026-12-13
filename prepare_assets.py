"""Fetch external assets into a fresh DSW checkout. No generation or scoring."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import os
import shutil

ROOT = Path(__file__).resolve().parent
REPOS = {
    "textseal-main": ("facebookresearch/textseal", "0b76bc64013081c570b8633d3d3585e3ee9a495a"),
    "DualGA-main": ("ZhongzeCai/DualGA", "cf5d7979c4a23415c0f6c12f6bd9c35bf9a3b8b9"),
    "research-baselines/DualGuard": ("hlee-top/DualGuard", "aad008ba799371ec854168e8b193b99e666b68b8"),
}
MODELS = {
    "assets/opt": ("facebook/opt-1.3b", "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"),
    "assets/qwen": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "experiments/supplement/llama31": ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"),
    "research-baselines/cbert": ("perceptiveshawty/compositional-bert-large-uncased", "c08de045c8ca917e7327d21ed525581330e638a4"),
    "experiments/supplement/nli-deberta": ("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"),
}
CORPUS = Path("wikitext-103-raw-train-0.parquet")
SHA = "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"


def fetch_code():
    for folder, (slug, rev) in REPOS.items():
        dest = Path(folder)
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True, parents=True)
            subprocess.run(["git","clone","--no-checkout","https://github.com/"+slug+".git",folder],check=True)
            subprocess.run(["git","-C",folder,"checkout","--detach",rev],check=True)
        if not (dest / ".git").exists():
            raise RuntimeError(f"Expected a Git checkout at {folder}")
        actual = subprocess.check_output(["git","-C",folder,"rev-parse","HEAD"],text=True).strip()
        if actual != rev:
            raise RuntimeError(f"Expected {rev} at {folder}, found {actual}")
        print(slug, actual)


def fetch_data():
    from huggingface_hub import hf_hub_download
    source = CORPUS if CORPUS.exists() else Path(hf_hub_download(
        "Salesforce/wikitext","wikitext-103-raw-v1/train-00000-of-00002.parquet",repo_type="dataset"))
    with source.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != SHA:
            raise RuntimeError("Unexpected WikiText shard checksum")
    if source != CORPUS:
        shutil.copyfile(source,CORPUS)
    print("Verified",CORPUS)


def fetch_models():
    from huggingface_hub import snapshot_download
    for dest, (repo, revision) in MODELS.items():
        pin = Path(dest)/".dsw-revision"
        ref = pin.read_text().strip() if pin.exists() else revision
        if ref != revision:
            raise RuntimeError(f"Unexpected model revision in {pin}")
        print(repo,ref,flush=True)
        snapshot_download(repo,revision=ref,local_dir=dest,
                          allow_patterns=["*.json","*.txt","*.model","*.safetensors","*.tiktoken","*.jinja","pytorch_model*.bin"])
        pin.write_text(ref+"\n")


if __name__ == "__main__":
    os.chdir(ROOT)
    actions = {"code":fetch_code, "data":fetch_data, "models":fetch_models}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=[*actions,"all"])
    stage = p.parse_args().stage
    for name, fn in actions.items():
        if stage in (name,"all"):
            fn()
