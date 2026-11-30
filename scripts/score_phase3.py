"""DINO, CLIP-I, and CLIP-T for LoRA images. Same procedure as Phase 1.

CLIP-T uses the prompt stored with the image, including zwx.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from configs.subjects import SUBJECTS  # noqa: E402
from score_phase1 import (  # noqa: E402
    CLIP_ID,
    DINO_ID,
    device,
    embed_clip_images,
    embed_clip_texts,
    embed_dino,
    mean_vs_reals,
    real_paths,
    round6,
)

DEFAULT_SAMPLES = ROOT / "phase3" / "samples"
DEFAULT_OUT = ROOT / "phase3" / "metrics.json"


def subject_rows(folder):
    rows = json.loads((folder / "metadata.json").read_text())
    if len(rows) != 100:
        raise SystemExit(f"{folder} metadata has {len(rows)} rows, expected 100")
    files = []
    prompts = []
    seen = set()
    for row in rows:
        if row["file"] in seen:
            raise SystemExit(f"duplicate file in {folder}: {row['file']}")
        seen.add(row["file"])
        if "zwx" not in row["prompt"]:
            raise SystemExit(f"prompt is missing zwx: {row['prompt']}")
        path = folder / row["file"]
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing image {path}")
        files.append(path)
        prompts.append(row["prompt"])
    return files, prompts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--subject", action="append", dest="subjects")
    parser.add_argument("--method", default="dreambooth-lora")
    parser.add_argument("--phase", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    names = args.subjects if args.subjects else [subject["name"] for subject in SUBJECTS]
    chosen = device()
    print(f"device={chosen}")
    dino = AutoModel.from_pretrained(DINO_ID).to(chosen).eval()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(chosen).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)

    per_subject = {}
    dino_scores = []
    clip_i_scores = []
    clip_t_scores = []

    for name in names:
        folder = args.samples_dir / name
        generated_paths, prompts = subject_rows(folder)
        reals = real_paths(name)

        dino_gen = embed_dino(generated_paths, dino, chosen)
        dino_real = embed_dino(reals, dino, chosen)
        dino_per_image = mean_vs_reals(dino_gen, dino_real)

        clip_gen = embed_clip_images(generated_paths, clip, processor, chosen)
        clip_real = embed_clip_images(reals, clip, processor, chosen)
        clip_i_per_image = mean_vs_reals(clip_gen, clip_real)

        clip_text = embed_clip_texts(prompts, clip, processor, chosen)
        clip_t_per_image = F.cosine_similarity(clip_gen.float(), clip_text.float(), dim=-1)

        per_subject[name] = {
            "num_images": len(generated_paths),
            "num_real": len(reals),
            "dino": round6(dino_per_image.mean()),
            "clip_i": round6(clip_i_per_image.mean()),
            "clip_t": round6(clip_t_per_image.mean()),
        }
        dino_scores.append(dino_per_image)
        clip_i_scores.append(clip_i_per_image)
        clip_t_scores.append(clip_t_per_image)
        print(
            f"{name}  real={len(reals)}  "
            f"DINO={per_subject[name]['dino']:.4f}  "
            f"CLIP-I={per_subject[name]['clip_i']:.4f}  "
            f"CLIP-T={per_subject[name]['clip_t']:.4f}"
        )

    dino_all = torch.cat(dino_scores)
    clip_i_all = torch.cat(clip_i_scores)
    clip_t_all = torch.cat(clip_t_scores)
    expected = 100 * len(names)
    if dino_all.shape[0] != expected:
        raise SystemExit(f"expected {expected} images, got {dino_all.shape[0]}")

    metrics = {
        "phase": args.phase,
        "method": args.method,
        "num_images": expected,
        "dino_model": DINO_ID,
        "clip_model": CLIP_ID,
        "clip_t_prompt": "stored prompt, including zwx",
        "dino": round6(dino_all.mean()),
        "clip_i": round6(clip_i_all.mean()),
        "clip_t": round6(clip_t_all.mean()),
        "subjects": per_subject,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        f"all {expected}  DINO={metrics['dino']:.4f}  "
        f"CLIP-I={metrics['clip_i']:.4f}  CLIP-T={metrics['clip_t']:.4f}"
    )
    print(f"wrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
