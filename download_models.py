from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PROJECT_ROOT / "models"
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"

ESMC_REPO_ID = "biohub/ESMC-300M"
ESM3_REPO_ID = "biohub/esm3-sm-open-v1"
ESM3_FILES = (
    "data/weights/esm3_sm_open_v1.pth",
    "data/weights/esm3_structure_encoder_v0.pth",
)

JANUS_REPO_COMMIT = "7ef53fde72c9b9b715b0a9f2f80910ebf927bd59"
JANUS_CHECKPOINT_URL = (
    "https://raw.githubusercontent.com/compbiomed-unito/JanusDDG/"
    f"{JANUS_REPO_COMMIT}/models/JanusDDG_fine_tuned.pth"
)
ESM2_FILES = (
    (
        "https://dl.fbaipublicfiles.com/fair-esm/models/"
        "esm2_t33_650M_UR50D.pt",
        "esm2_t33_650M_UR50D.pt",
    ),
    (
        "https://dl.fbaipublicfiles.com/fair-esm/regression/"
        "esm2_t33_650M_UR50D-contact-regression.pt",
        "esm2_t33_650M_UR50D-contact-regression.pt",
    ),
)


def _is_downloaded(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as model_file:
        return not model_file.read(128).startswith(LFS_POINTER_HEADER)


def _torch_download_url(url: str, destination: Path) -> None:
    import torch

    torch.hub.download_url_to_file(url, str(destination), progress=True)


def _download_url_if_missing(url: str, destination: Path) -> None:
    if _is_downloaded(destination):
        print(f"Already present: {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        print(f"Downloading {url}")
        _torch_download_url(url, temporary_path)
        if not _is_downloaded(temporary_path):
            raise RuntimeError(f"Download did not produce a valid model file: {url}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _ensure_deepsolnet_checkpoint() -> None:
    submodule_root = MODEL_ROOT / "DeepSolNet"
    checkpoint = submodule_root / "data/models/solubility_model.pth"
    if _is_downloaded(checkpoint):
        print(f"Already present: {checkpoint}")
        return
    if not (submodule_root / ".git").exists():
        raise RuntimeError(
            "DeepSolNet is not initialized. Run "
            "`git submodule update --init models/DeepSolNet` first."
        )
    if shutil.which("git-lfs") is None:
        raise RuntimeError(
            "Git LFS is required for the DeepSolNet classifier checkpoint. "
            "Install Git LFS, then rerun this script."
        )

    relative_checkpoint = "data/models/solubility_model.pth"
    print(f"Downloading {checkpoint} with Git LFS")
    subprocess.run(
        ["git", "lfs", "pull", f"--include={relative_checkpoint}"],
        cwd=submodule_root,
        check=True,
    )
    if not _is_downloaded(checkpoint):
        raise RuntimeError(f"Git LFS did not provide the classifier checkpoint: {checkpoint}")


def _ensure_esmc_snapshot() -> None:
    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(repo_id=ESMC_REPO_ID)
    print(f"ESMC model available in the Hugging Face cache: {snapshot_path}")


def _ensure_esm3_weights() -> None:
    from huggingface_hub import snapshot_download

    model_root = MODEL_ROOT / "esm3-sm-open-v1"
    missing_files = [
        filename for filename in ESM3_FILES if not _is_downloaded(model_root / filename)
    ]
    if not missing_files:
        print(f"ESM3 weights already present: {model_root}")
        return

    print(f"Downloading missing ESM3 weights to {model_root}")
    snapshot_download(
        repo_id=ESM3_REPO_ID,
        local_dir=str(model_root),
        allow_patterns=missing_files,
    )
    missing_files = [
        filename for filename in missing_files if not _is_downloaded(model_root / filename)
    ]
    if missing_files:
        raise RuntimeError(f"ESM3 download did not provide: {', '.join(missing_files)}")


def _ensure_janus_checkpoint() -> None:
    checkpoint = MODEL_ROOT / "JanusDDG/models/JanusDDG_fine_tuned.pth"
    _download_url_if_missing(JANUS_CHECKPOINT_URL, checkpoint)


def _ensure_janus_esm2_weights() -> None:
    checkpoint_dir = MODEL_ROOT / "JanusDDG/torch_cache/hub/checkpoints"
    for url, filename in ESM2_FILES:
        _download_url_if_missing(url, checkpoint_dir / filename)


def main() -> None:
    _ensure_deepsolnet_checkpoint()
    _ensure_esmc_snapshot()
    _ensure_esm3_weights()
    _ensure_janus_checkpoint()
    _ensure_janus_esm2_weights()
    print("All scorer model files are ready.")


if __name__ == "__main__":
    main()
