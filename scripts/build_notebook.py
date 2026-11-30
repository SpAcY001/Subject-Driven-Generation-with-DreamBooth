"""Write notebooks/01_explore_data.ipynb."""

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

nb = new_notebook()
nb.cells = [
    new_markdown_cell(
        """# Subject-driven generation

Eight subjects, one token, `zwx`. Phase 1 is pretrained Stable Diffusion, so "a dog on the beach" is a new dog every time. Phase 2 is a full DreamBooth fine-tune, 400 steps, text encoder on, prior preservation on. Phase 3 is the same idea with LoRA, prior preservation still on. The ablation trains dog and backpack again with LoRA and prior preservation off.

The storyboard at the end is just the Phase 2 dog in eight scenes. It is not another score.
"""
    ),
    new_code_cell(
        """%matplotlib inline
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.subjects import DOG_FIGURE_PROMPT_INDICES, prompt_rows, subject_by_name

PHASE1 = ROOT / "phase1" / "outputs"
PHASE2 = ROOT / "phase2" / "outputs"
PHASE3 = ROOT / "phase3" / "samples"
ABLATE = ROOT / "phase3" / "ablation_samples"
STORY = ROOT / "storyboard" / "dog"
REFS = ROOT / "data" / "references_512"


def show_grid(items, ncols, figsize):
    nrows = (len(items) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = list(axes.ravel()) if hasattr(axes, "ravel") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, (image, title) in zip(axes, items):
        ax.imshow(image)
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=9)
    fig.tight_layout()
    plt.show()


def must(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return Image.open(path)
"""
    ),
    new_markdown_cell(
        """## Our dog and the backpack

These are the photos the models train on. The dog is a corgi. The backpack is the other ablation subject.
"""
    ),
    new_code_cell(
        """for name in ("dog", "backpack"):
    paths = sorted((REFS / name).glob("*.png"))
    show_grid([(Image.open(path), name) for path in paths], ncols=len(paths), figsize=(2.2 * len(paths), 2.6))
    print(name, len(paths), "photos")
"""
    ),
    new_markdown_cell(
        """## Same dog, three methods

Each row is one sample of the same prompt. Left is pretrained, middle is the full fine-tune, right is LoRA with prior preservation on. The fine-tune and the LoRA prompts include `zwx`.
"""
    ),
    new_code_cell(
        """dog = subject_by_name("dog")
rows = prompt_rows(dog)
for index in DOG_FIGURE_PROMPT_INDICES:
    row = rows[index]
    items = [
        (must(PHASE1 / "dog" / f"p{index:02d}_s0.png"), "phase 1"),
        (must(PHASE2 / "dog" / "images" / f"p{index:02d}_s0.png"), "phase 2"),
        (must(PHASE3 / "dog" / f"p{index:02d}_s0.png"), "LoRA"),
    ]
    show_grid(items, ncols=3, figsize=(9, 3.2))
    print(row["phase1"])
    print(row["phase2"])
"""
    ),
    new_markdown_cell(
        """## Prior preservation off

Dog and backpack only. Top row is LoRA with prior preservation. Bottom row is the same prompt and the same seeds with prior preservation off, so there are no class images. Without the safeguard the picture stays closer to the training photos.
"""
    ),
    new_code_cell(
        """for name in ("dog", "backpack"):
    print(name)
    for label, root in (("prior on", PHASE3), ("prior off", ABLATE)):
        paths = [root / name / f"p02_s{sample}.png" for sample in range(4)]
        show_grid(
            [(must(path), label if sample == 0 else "") for sample, path in enumerate(paths)],
            ncols=4,
            figsize=(12, 3.2),
        )
    print(prompt_rows(subject_by_name(name))[2]["phase2"])
"""
    ),
    new_markdown_cell(
        """## Storyboard

Eight frames from the Phase 2 dog model. New scenes, same dog. This is the demo, not a score.
"""
    ),
    new_code_cell(
        """frames = [
    "a zwx dog on the beach",
    "a zwx dog in the snow",
    "a zwx dog in the jungle",
    "a zwx dog wearing a red hat",
    "a zwx dog with a city in the background",
    "a zwx dog with a mountain in the background",
    "a zwx dog in a chef outfit",
    "a zwx dog on a street at night",
]
paths = [STORY / f"{index:02d}.png" for index in range(1, 9)]
show_grid(
    [(must(path), prompt) for path, prompt in zip(paths, frames)],
    ncols=4,
    figsize=(14, 7.2),
)
for path, prompt in zip(paths, frames):
    print(path.name, prompt)
"""
    ),
    new_markdown_cell(
        """## Scores

DINO and CLIP-I compare each generated image with the real photos of that subject. CLIP-T uses the prompt stored with the image. Phase 2 and LoRA prompts include `zwx`. The paper's fine-tuned Stable Diffusion numbers are DINO 0.668, CLIP-I 0.803, CLIP-T 0.305.
"""
    ),
    new_code_cell(
        """def print_table(title, path):
    metrics = json.loads(path.read_text())
    print(title)
    print(f"{'':20} {'DINO':>8} {'CLIP-I':>8} {'CLIP-T':>8}")
    print(
        f"{'all ' + str(metrics['num_images']):20} "
        f"{metrics['dino']:8.3f} {metrics['clip_i']:8.3f} {metrics['clip_t']:8.3f}"
    )
    for name, row in metrics["subjects"].items():
        print(f"{name:20} {row['dino']:8.3f} {row['clip_i']:8.3f} {row['clip_t']:8.3f}")
    print()


print_table("Phase 1, pretrained", ROOT / "phase1" / "metrics.json")
print_table("Phase 2, DreamBooth", ROOT / "phase2" / "metrics.json")
print_table("Phase 3, LoRA, prior on", ROOT / "phase3" / "metrics.json")
print_table("Ablation, LoRA, prior off", ROOT / "phase3" / "ablation_metrics.json")
"""
    ),
]

out = ROOT / "notebooks" / "01_explore_data.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, out)
print(out)
