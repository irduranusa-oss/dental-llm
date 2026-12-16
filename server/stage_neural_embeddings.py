"""Build-only fetch of immutable public artifacts; no tenant information."""
from pathlib import Path
import os
import requests
from server.neural_embeddings import (
    MODEL_REPO, MODEL_REVISION, MODEL_FILE, MODEL_SHA256,
    TOKENIZER_SHA256, verify_artifact,
)

def stage(root: Path):
    for name, sha in ((MODEL_FILE, MODEL_SHA256), ("tokenizer.json", TOKENIZER_SHA256)):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".partial")
        try:
            with requests.get(f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{name}",
                              stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                total = 0
                with tmp.open("wb") as f:
                    for block in response.iter_content(1024 * 1024):
                        total += len(block)
                        if total > 256 * 1024 * 1024:
                            raise RuntimeError("embedding_artifact_too_large")
                        f.write(block)
            verify_artifact(tmp, sha)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    stage(Path(__file__).resolve().parent / "weights" / "e5")
