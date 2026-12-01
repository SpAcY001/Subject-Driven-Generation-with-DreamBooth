"""Phase 1 images and class images from pretrained Stable Diffusion, Phase 2 images from
the fine-tuned DreamBooth models, and Phase 3 images from the LoRA weights."""

import argparse
import json
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.subjects import (  # noqa: E402
    GUIDANCE_SCALE,
    IMAGES_PER_PROMPT,
    MODEL_ID,
    NUM_CLASS_IMAGES,
    NUM_INFERENCE_STEPS,
    RESOLUTION,
    SUBJECTS,
    class_names,
    class_prompt,
    prompt_rows,
    sample_seed,
    subject_by_name,
)

PHASE1_DIR = ROOT / "phase1" / "outputs"
CLASS_DIR = ROOT / "phase2" / "class_images"
PHASE2_DIR = ROOT / "phase2" / "outputs"
PHASE3_LORA_DIR = ROOT / "phase3" / "outputs"
PHASE3_DIR = ROOT / "phase3" / "samples"


def device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_pipeline(model=MODEL_ID):
    chosen = device()
    # fp16 on the GPU. diffusers 0.39 takes torch_dtype.
    dtype = torch.float16 if chosen in {"mps", "cuda"} else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model, torch_dtype=dtype)
    pipe = pipe.to(chosen)
    pipe.set_progress_bar_config(disable=True)
    return pipe, chosen


def write_metadata(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "metadata.json"
    existing = []
    if path.exists():
        existing = json.loads(path.read_text())
    by_file = {row["file"]: row for row in existing}
    for row in rows:
        by_file[row["file"]] = row
    path.write_text(json.dumps(list(by_file.values()), indent=2))


def generate_one(pipe, prompt, seed, path):
    if path.exists() and path.stat().st_size > 0:
        print(f"skip {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipe(
        prompt,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        height=RESOLUTION,
        width=RESOLUTION,
        generator=generator,
    )
    result.images[0].save(path)
    shown = path.resolve().relative_to(ROOT)
    print(f"wrote {shown}  seed={seed}  {prompt}")


def phase1(pipe, subjects, prompt_indices, samples=IMAGES_PER_PROMPT):
    for subject in subjects:
        rows = prompt_rows(subject)
        if prompt_indices is not None:
            rows = [row for row in rows if row["index"] in prompt_indices]
        folder = PHASE1_DIR / subject["name"]
        metadata = []
        for row in rows:
            for sample_index in range(samples):
                seed = sample_seed("phase1", subject["name"], row["index"], sample_index)
                filename = f"p{row['index']:02d}_s{sample_index}.png"
                path = folder / filename
                generate_one(pipe, row["phase1"], seed, path)
                metadata.append(
                    {
                        "file": filename,
                        "prompt_index": row["index"],
                        "sample_index": sample_index,
                        "prompt": row["phase1"],
                        "seed": seed,
                    }
                )
        write_metadata(folder, metadata)


def load_lora_pipeline(lora_dir):
    from huggingface_hub import snapshot_download

    source = snapshot_download(MODEL_ID, local_files_only=True)
    pipe, chosen = load_pipeline(source)
    # The checker replaces some samples with a black image.
    pipe.safety_checker = None
    pipe.load_lora_weights(str(lora_dir), weight_name="pytorch_lora_weights.safetensors")
    return pipe, chosen


def phase2(subjects, prompt_indices, samples=IMAGES_PER_PROMPT):
    # Each subject has its own fine-tune. Images go in images/, next to the saved pipeline.
    for subject in subjects:
        model_dir = PHASE2_DIR / subject["name"]
        if not (model_dir / "model_index.json").is_file():
            raise SystemExit(f"No trained model for {subject['name']} in {model_dir}. Run phase2/train.sh first.")
        pipe, _ = load_pipeline(model_dir)
        # The checker replaces some samples with a black image. Leave it off.
        pipe.safety_checker = None
        rows = prompt_rows(subject)
        if prompt_indices is not None:
            rows = [row for row in rows if row["index"] in prompt_indices]
        folder = model_dir / "images"
        metadata = []
        for row in rows:
            if "zwx" not in row["phase2"]:
                raise SystemExit(f"Phase 2 prompt is missing zwx: {row['phase2']}")
            for sample_index in range(samples):
                # Phase 2 has its own seeds. Phase 1 and Phase 3 share the "phase1" seeds.
                seed = sample_seed("phase2", subject["name"], row["index"], sample_index)
                filename = f"p{row['index']:02d}_s{sample_index}.png"
                path = folder / filename
                generate_one(pipe, row["phase2"], seed, path)
                metadata.append(
                    {
                        "file": filename,
                        "prompt_index": row["index"],
                        "sample_index": sample_index,
                        "prompt": row["phase2"],
                        "seed": seed,
                    }
                )
        write_metadata(folder, metadata)
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def phase3(subjects, prompt_indices, samples=IMAGES_PER_PROMPT, lora_root=None, samples_root=None):
    # LoRA on the pretrained model. Same prompts as Phase 2, same seeds as Phase 1.
    lora_root = PHASE3_LORA_DIR if lora_root is None else Path(lora_root)
    samples_root = PHASE3_DIR if samples_root is None else Path(samples_root)
    if not lora_root.is_absolute():
        lora_root = ROOT / lora_root
    if not samples_root.is_absolute():
        samples_root = ROOT / samples_root
    for subject in subjects:
        lora_dir = lora_root / subject["name"]
        weights = lora_dir / "pytorch_lora_weights.safetensors"
        if not weights.is_file():
            raise SystemExit(f"no LoRA weights in {lora_dir.relative_to(ROOT)}. Run phase3/train.sh first.")
        pipe, _ = load_lora_pipeline(lora_dir)
        rows = prompt_rows(subject)
        if prompt_indices is not None:
            rows = [row for row in rows if row["index"] in prompt_indices]
        folder = samples_root / subject["name"]
        metadata = []
        for row in rows:
            for sample_index in range(samples):
                seed = sample_seed("phase1", subject["name"], row["index"], sample_index)
                filename = f"p{row['index']:02d}_s{sample_index}.png"
                path = folder / filename
                generate_one(pipe, row["phase2"], seed, path)
                metadata.append(
                    {
                        "file": filename,
                        "prompt_index": row["index"],
                        "sample_index": sample_index,
                        "prompt": row["phase2"],
                        "phase1_prompt": row["phase1"],
                        "seed": seed,
                    }
                )
        write_metadata(folder, metadata)
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def class_images(pipe, names):
    for class_name in names:
        prompt = class_prompt(class_name)
        folder = CLASS_DIR / class_name
        metadata = []
        for sample_index in range(NUM_CLASS_IMAGES):
            seed = sample_seed("class", class_name, 0, sample_index)
            filename = f"{sample_index:04d}.png"
            path = folder / filename
            generate_one(pipe, prompt, seed, path)
            metadata.append(
                {
                    "file": filename,
                    "prompt": prompt,
                    "sample_index": sample_index,
                    "seed": seed,
                }
            )
        write_metadata(folder, metadata)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1", action="store_true")
    parser.add_argument("--class-images", action="store_true")
    parser.add_argument("--phase2", action="store_true", help="Needs the models from phase2/train.sh.")
    parser.add_argument("--phase3", action="store_true", help="Needs the LoRA weights from phase3/train.sh.")
    parser.add_argument("--lora-root", type=Path, default=None)
    parser.add_argument("--samples-root", type=Path, default=None)
    parser.add_argument("--subject", action="append", dest="subjects")
    parser.add_argument("--class-name", action="append", dest="class_names")
    parser.add_argument("--prompt-index", type=int, action="append", dest="prompt_indices")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One image: a dog on the beach.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not (args.phase1 or args.class_images or args.phase2 or args.phase3 or args.smoke):
        raise SystemExit("Choose --smoke, --phase1, --class-images, --phase2, and/or --phase3.")

    if args.subjects:
        subjects = [subject_by_name(name) for name in args.subjects]
    else:
        subjects = SUBJECTS
    prompt_indices = set(args.prompt_indices) if args.prompt_indices else None

    if args.phase2:
        # Each subject has its own fine-tuned model, loaded inside phase2().
        print(f"device={device()} models={PHASE2_DIR.relative_to(ROOT)}")
        phase2(subjects, prompt_indices)
        if not (args.phase1 or args.class_images or args.phase3 or args.smoke):
            return

    if args.phase3:
        print(f"device={device()} lora={PHASE3_LORA_DIR.relative_to(ROOT)}")
        phase3(subjects, prompt_indices, lora_root=args.lora_root, samples_root=args.samples_root)
        if not (args.phase1 or args.class_images or args.smoke):
            return

    pipe, chosen = load_pipeline()
    print(f"device={chosen} model={MODEL_ID}")

    if args.smoke:
        phase1(pipe, [subject_by_name("dog")], [2], samples=1)
        return

    if args.phase1:
        phase1(pipe, subjects, prompt_indices)

    if args.class_images:
        names = args.class_names if args.class_names else class_names()
        class_images(pipe, names)


if __name__ == "__main__":
    main()
