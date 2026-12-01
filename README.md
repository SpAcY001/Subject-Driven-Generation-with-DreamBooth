# Subject-Driven Generation with DreamBooth

CMPE 261 project. We fine-tune Stable Diffusion so one subject stays the same when the prompt changes.

"a dog on the beach" gives a new dog every time. We use a few photos of one subject and a token, `zwx`. After training, "a zwx dog on the beach" should be that same dog.

## Team

- Ritwik Reddy Konuganti (019151535)
- Naga Vijay Pavan Singampalli (019151743)

## Where we are

Phase 1, Phase 2, and Phase 3 are done. The ablation and the dog storyboard are done too.

- 8 subjects, 43 photos in `data/references/`. The 512 crops used for training are in `data/references_512/`.
- 800 pretrained images: 8 subjects x 25 prompts x 4. Prompts are class-only (`a dog on the beach`, no `zwx`). They live in `phase1/outputs/{subject}/`.
- 1,200 class images, 200 each for dog, cat, backpack, clock, teapot, and sneaker, in `phase2/class_images/`. dog2 reuses dog, cat2 reuses cat. These are the prior-preservation inputs. We do not score them.
- Phase 2 is a full DreamBooth fine-tune, one model per subject, in `phase2/outputs/{subject}/`. Prior preservation on, text encoder on, 400 steps, learning rate 5e-6, prior loss weight 1.0, 200 class images, resolution 512. The 800 images are in `phase2/outputs/{subject}/images/`.
- Phase 3 is DreamBooth-LoRA, prior preservation still on. Rank 4, learning rate 1e-4, 800 steps. Weights are in `phase3/outputs/{subject}/`. The 800 images are in `phase3/samples/{subject}/`.
- Ablation: dog and backpack again, LoRA, prior preservation off, no class images. 200 images in `phase3/ablation_samples/`.
- Storyboard: 8 frames of our dog from the Phase 2 model, in `storyboard/dog/`. Demo only. Not scored.

The pngs and the weights stay on the HPC. They are gitignored.

The notebook shows the dog and the backpack, Phase 1 against Phase 2 against LoRA, the prior-off row, the storyboard, and the score tables.

UNet-only at 800 steps put the dog on the beach but it was often a different dog. Training the text encoder for 800 steps kept the corgi and then copied the training photos. 400 steps at 5e-6 with the text encoder on is the Phase 2 run we kept.

## Scores

DINO and CLIP-I compare each generated image with the real photos of that same subject, then we average. CLIP-T compares the image with the prompt stored in that image's `metadata.json`, including `zwx` for Phase 2 and LoRA. DINO is `facebook/dino-vits16` (CLS token). CLIP is `openai/clip-vit-base-patch32`.

| | DINO | CLIP-I | CLIP-T |
|---|---:|---:|---:|
| Phase 1, pretrained, 800 | 0.351 | 0.732 | 0.329 |
| Phase 2, full DreamBooth, 800 | 0.695 | 0.874 | 0.264 |
| Phase 3, LoRA, prior on, 800 | 0.608 | 0.808 | 0.315 |
| Ablation, LoRA, prior off, 200 | 0.619 | 0.833 | 0.303 |
| Paper, fine-tuned SD | 0.668 | 0.803 | 0.305 |

Phase 1, per subject:

| | DINO | CLIP-I | CLIP-T |
|---|---:|---:|---:|
| dog | 0.205 | 0.694 | 0.330 |
| dog2 | 0.115 | 0.703 | 0.332 |
| cat | 0.516 | 0.759 | 0.334 |
| cat2 | 0.506 | 0.740 | 0.328 |
| backpack | 0.334 | 0.777 | 0.327 |
| clock | 0.335 | 0.746 | 0.314 |
| teapot | 0.383 | 0.772 | 0.355 |
| colorful_sneaker | 0.416 | 0.664 | 0.311 |

Phase 2, per subject:

| | DINO | CLIP-I | CLIP-T |
|---|---:|---:|---:|
| dog | 0.825 | 0.882 | 0.276 |
| dog2 | 0.800 | 0.886 | 0.245 |
| cat | 0.847 | 0.929 | 0.247 |
| cat2 | 0.790 | 0.890 | 0.258 |
| backpack | 0.572 | 0.868 | 0.283 |
| clock | 0.534 | 0.853 | 0.257 |
| teapot | 0.408 | 0.842 | 0.256 |
| colorful_sneaker | 0.786 | 0.839 | 0.291 |

Phase 3, LoRA, prior on, per subject:

| | DINO | CLIP-I | CLIP-T |
|---|---:|---:|---:|
| dog | 0.679 | 0.806 | 0.321 |
| dog2 | 0.664 | 0.803 | 0.303 |
| cat | 0.757 | 0.851 | 0.300 |
| cat2 | 0.694 | 0.800 | 0.318 |
| backpack | 0.527 | 0.841 | 0.315 |
| clock | 0.467 | 0.804 | 0.297 |
| teapot | 0.402 | 0.782 | 0.344 |
| colorful_sneaker | 0.674 | 0.773 | 0.319 |

Ablation, same two subjects, prior on versus prior off:

| | DINO on | DINO off | CLIP-I on | CLIP-I off | CLIP-T on | CLIP-T off |
|---|---:|---:|---:|---:|---:|---:|
| dog | 0.679 | 0.707 | 0.806 | 0.836 | 0.321 | 0.301 |
| backpack | 0.527 | 0.531 | 0.841 | 0.830 | 0.315 | 0.305 |

DINO is the identity number. Phase 1 is low because the model draws a dog, not our dog. Phase 2 is the one we are keeping: DINO 0.695 and CLIP-I 0.874, both above the paper (0.668 and 0.803). CLIP-T is 0.264. The prompt still has `zwx`, and the dog stays our dog, so the text match drops.

LoRA is the smaller train. DINO goes to 0.608, still way above 0.351. CLIP-T comes back up to 0.315, so it follows the prompt a bit more and the subject a bit less. Dogs and cats score high. The teapot is the low one in both trained runs.

Prior off is only dog and backpack. Dog DINO goes from 0.679 to 0.707. Backpack stays around 0.53. CLIP-T drops a little. The beach picture with prior off is still a beach. It did not paste the training photo back.

## Repo

- `data/references/` original photos
- `data/references_512/` training crops
- `configs/subjects.py` subjects, token `zwx`, and the 25 prompts
- `notebooks/01_explore_data.ipynb` the figures and the score tables
- `scripts/generate.py` Phase 1, class images, Phase 2, and LoRA images
- `scripts/score_phase1.py`, `scripts/score_phase2.py`, `scripts/score_phase3.py`
- `scripts/score_extra.py` the real-photo reference and the `zwx` check
- `scripts/measure_cost.sh` training time and peak GPU memory for one run
- `scripts/storyboard.py` the 8 dog frames
- `phase2/train.sh` the full fine-tune command we kept: U-Net and text encoder, 400 steps
- `phase3/train.sh` the LoRA command, prior preservation on
- `phase1/metrics.json`, `phase2/metrics.json`, `phase3/metrics.json`, `phase3/ablation_metrics.json`
- `extra/` results from the real-photo, `zwx`, and cost checks

Live subjects use the outfit prompt list. Objects use the scene prompt list. One token for every subject, because each subject is its own fine-tune.

## HPC

Jobs run on a GPU node, not the login node. The venv is `.venv` and it picks up the cluster PyTorch (`ml/torch/2.6`). GPU nodes have no internet, so weights get downloaded on `coe-hpc1` first. We skip `cs001` and `cs002`. Those A100s refuse CUDA calls.

Phase 1 and the class images come first. The other phases need the class images.

```bash
# Phase 1 images and class images, then the Phase 1 scores
sbatch scripts/generate.sbatch
sbatch scripts/score_phase1.sbatch

# Phase 2: dog, then the other seven, then the images and the scores
SUBJECT=dog sbatch phase2/train.sbatch
sbatch phase2/train_rest.sbatch
sbatch scripts/generate_phase2.sbatch
sbatch scripts/score_phase2.sbatch

# Phase 3: dog, then the other seven and all 800 images, then the scores
SUBJECT=dog sbatch phase3/train.sbatch
sbatch phase3/train_rest.sbatch
sbatch scripts/score_phase3.sbatch

# Prior-off test, storyboard, and the extra checks
sbatch phase3/ablation.sbatch
sbatch scripts/storyboard.sbatch
sbatch scripts/extra_checks.sbatch
```

Wait for each job to finish before you submit the next one that needs its output. Generation skips files that are already there, so move or delete a subject's old images before you make new ones from a retrained model.

## Papers

- Ruiz et al. DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation. CVPR 2023. https://arxiv.org/abs/2208.12242
- Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR 2022.
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
