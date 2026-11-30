"""Eight frames of our dog from the Phase 2 fine-tune. Not a score column."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from generate import generate_one, load_pipeline  # noqa: E402

MODEL = ROOT / "phase2" / "outputs" / "dog"
OUT = ROOT / "storyboard" / "dog"

# A short walk through new scenes. The token stays in every line.
FRAMES = [
    "a zwx dog on the beach",
    "a zwx dog in the snow",
    "a zwx dog in the jungle",
    "a zwx dog wearing a red hat",
    "a zwx dog with a city in the background",
    "a zwx dog with a mountain in the background",
    "a zwx dog in a chef outfit",
    "a zwx dog on a street at night",
]


def main():
    if not (MODEL / "model_index.json").is_file():
        raise SystemExit(f"no Phase 2 dog model in {MODEL}")
    pipe, chosen = load_pipeline(MODEL)
    pipe.safety_checker = None
    print(f"device={chosen}")
    OUT.mkdir(parents=True, exist_ok=True)
    for index, prompt in enumerate(FRAMES, start=1):
        path = OUT / f"{index:02d}.png"
        # Fixed seeds so a rerun skips the frames that are already there.
        generate_one(pipe, prompt, 261000 + index, path)
        print(f"{index:02d}  {prompt}")


if __name__ == "__main__":
    main()
