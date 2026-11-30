"""Write notebooks/02_phase2_results.ipynb."""

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

nb = new_notebook()
nb.cells = [
    new_markdown_cell(
        """# Phase 2

One fine-tune per subject. Text encoder on, 400 steps, lr 5e-6, prior preservation on. Prompts include `zwx`. The numbers we report are in `phase2/metrics.json`. CLIP-T keeps `zwx`.
"""
    ),
    new_code_cell(
        """from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.subjects import DOG_FIGURE_PROMPT_INDICES, SUBJECTS, prompt_rows, subject_by_name

REFERENCES_512 = ROOT / "data" / "references_512"
PHASE1 = ROOT / "phase1" / "outputs"
PHASE2 = ROOT / "phase2" / "outputs"

phase1 = json.loads((ROOT / "phase1" / "metrics.json").read_text())
phase2 = json.loads((ROOT / "phase2" / "metrics.json").read_text())
PAPER = {"dino": 0.668, "clip_i": 0.803, "clip_t": 0.305}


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
"""
    ),
    new_markdown_cell(
        """## Scores

Same three scores as Phase 1. CLIP-T uses the prompt saved with the image, so Phase 2 still has `zwx` in it.
"""
    ),
    new_code_cell(
        """print(f"{'':18} {'DINO':>15} {'CLIP-I':>15} {'CLIP-T':>15}")
print(f"{'':18} {'P1':>7} {'P2':>7} {'P1':>7} {'P2':>7} {'P1':>7} {'P2':>7}")
rows = [("all 800", phase1, phase2)] + [
    (s["name"], phase1["subjects"][s["name"]], phase2["subjects"][s["name"]]) for s in SUBJECTS
]
for name, a, b in rows:
    print(
        f"{name:18} {a['dino']:7.3f} {b['dino']:7.3f} {a['clip_i']:7.3f} {b['clip_i']:7.3f}"
        f" {a['clip_t']:7.3f} {b['clip_t']:7.3f}"
    )
print(f"{'paper (SD)':18} {'':7} {PAPER['dino']:7.3f} {'':7} {PAPER['clip_i']:7.3f} {'':7} {PAPER['clip_t']:7.3f}")
"""
    ),
    new_markdown_cell(
        """## The dog, before and after

Top row is our dog after the 512 crop. Under that, four pretrained images, then four from the fine-tune.
"""
    ),
    new_code_cell(
        """dog_refs = sorted((REFERENCES_512 / "dog").glob("*.png"))
show_grid([(Image.open(path), "reference") for path in dog_refs], ncols=5, figsize=(12, 2.8))

rows = prompt_rows(subject_by_name("dog"))
for index in DOG_FIGURE_PROMPT_INDICES:
    names = [f"p{index:02d}_s{sample}.png" for sample in range(4)]
    show_grid([(Image.open(PHASE1 / "dog" / name), "phase 1") for name in names], ncols=4, figsize=(12, 3.2))
    show_grid([(Image.open(PHASE2 / "dog" / "images" / name), "phase 2") for name in names], ncols=4, figsize=(12, 3.2))
    print(rows[index]["phase1"], " -> ", rows[index]["phase2"])
"""
    ),
    new_markdown_cell(
        """## Every subject

One row: a real photo, then pretrained and fine-tuned for jungle and beach, sample 0.
"""
    ),
    new_code_cell(
        """for subject in SUBJECTS:
    name = subject["name"]
    reference = sorted((REFERENCES_512 / name).glob("*.png"))[0]
    items = [(Image.open(reference), f"{name} reference")]
    for index in (0, 2):
        file = f"p{index:02d}_s0.png"
        items.append((Image.open(PHASE1 / name / file), f"phase 1, prompt {index}"))
        items.append((Image.open(PHASE2 / name / "images" / file), f"phase 2, prompt {index}"))
    show_grid(items, ncols=5, figsize=(13, 2.9))
"""
    ),
]

out = ROOT / "notebooks" / "02_phase2_results.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, out)
print(out)
