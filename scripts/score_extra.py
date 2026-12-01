"""Two checks that help read the scores. Neither one changes the main metrics.

1. Real photos: compare each real photo with the other photos of its subject
   (DINO and CLIP-I). This is the real-photo reference.
2. zwx: score the Phase 1 images with CLIP-T twice, once with their own prompts and
   once with the same prompts plus zwx.

Uses the same models and preprocessing as score_phase1.py. Needs the 800 Phase 1 images.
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

from configs.subjects import SUBJECTS, prompt_rows  # noqa: E402
from score_phase1 import (  # noqa: E402
    CLIP_ID,
    DINO_ID,
    device,
    embed_clip_images,
    embed_clip_texts,
    embed_dino,
    mean_vs_reals,
    real_paths,
    subject_rows,
)

DEFAULT_OUT = ROOT / "extra" / "score_checks.json"


def mean_vs_other_photos(features):
    """Mean cosine similarity between each photo and the other photos, not itself."""
    features = F.normalize(features.float(), dim=-1)
    similarity = features @ features.T
    return (similarity.sum(dim=1) - similarity.diag()) / (len(features) - 1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main():
    args = parse_args()
    chosen = device()
    print(f"device={chosen}")
    dino = AutoModel.from_pretrained(DINO_ID).to(chosen).eval()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(chosen).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)

    subjects = {}
    real_dino, real_clip, phase1_dino, plain_scores, zwx_scores = [], [], [], [], []
    for subject in SUBJECTS:
        name = subject["name"]
        reals = real_paths(name)
        dino_real = embed_dino(reals, dino, chosen)
        dino_photos = mean_vs_other_photos(dino_real)
        clip_photos = mean_vs_other_photos(embed_clip_images(reals, clip, processor, chosen))

        files, prompts = subject_rows(name)
        with_zwx = {row["phase1"]: row["phase2"] for row in prompt_rows(subject)}
        images = embed_clip_images(files, clip, processor, chosen)

        def clip_t(texts):
            encoded = embed_clip_texts(texts, clip, processor, chosen)
            return F.cosine_similarity(images.float(), encoded.float(), dim=-1)

        plain = clip_t(prompts)
        zwx = clip_t([with_zwx[prompt] for prompt in prompts])
        dino_phase1 = mean_vs_reals(embed_dino(files, dino, chosen), dino_real)

        subjects[name] = {
            "real_dino": dino_photos.mean().item(),
            "real_clip_i": clip_photos.mean().item(),
            "n_real": len(reals),
            "p1_clipt_plain": plain.mean().item(),
            "p1_clipt_zwx": zwx.mean().item(),
            "p1_dino": dino_phase1.mean().item(),
        }
        real_dino.append(dino_photos)
        real_clip.append(clip_photos)
        phase1_dino.append(dino_phase1)
        plain_scores.append(plain)
        zwx_scores.append(zwx)

    count = len(subjects)
    result = {
        "subjects": subjects,
        # photo_mean counts each photo once. subject_mean counts each subject once, and is the one we report.
        "photo_mean": {
            "dino": torch.cat(real_dino).mean().item(),
            "clip_i": torch.cat(real_clip).mean().item(),
        },
        "subject_mean": {
            "dino": sum(row["real_dino"] for row in subjects.values()) / count,
            "clip_i": sum(row["real_clip_i"] for row in subjects.values()) / count,
        },
        "phase1_check": {
            "dino": torch.cat(phase1_dino).mean().item(),
            "clipt_plain": torch.cat(plain_scores).mean().item(),
            "clipt_zwx": torch.cat(zwx_scores).mean().item(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in ("subject_mean", "phase1_check")}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
