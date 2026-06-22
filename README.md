# mmLIP: Multiplicity-Aware Vision-Language Learning

This repository contains my EPFL robotics project on vision-language models and uncertainty estimation, completed at the Visual Intelligence for Transportation Laboratory (VITA). The project studies a core weakness of standard image-text models: they usually treat each image and caption as a single deterministic pair, even though real image-text data is naturally many-to-many.

I built on the ProLIP codebase and implemented a local patch-token matching objective, which I call **mmLIP**. Instead of collapsing an image and a caption into one global embedding each, mmLIP searches over image patches and text tokens, selects the strongest local semantic match, and uses that selected pair for bidirectional contrastive learning.

## Why This Project Matters

Vision-language models such as CLIP learn by pulling matching image-text pairs together and pushing non-matching pairs apart. This works well at scale, but it assumes that each image has only one correct caption and that every other caption in the batch is wrong.

That assumption is often false. A single image can correctly match many captions, and one caption can describe many different images. For example, an image of a person walking in a train station could match "a person", "a person walking", "a train station", or "a person walking in a train station". This many-to-many structure is called **multiplicity**.

Ignoring multiplicity can create:

- false negatives during training,
- unstable or contradictory gradient signals,
- misleading evaluation results,
- weak fine-grained alignment between visual regions and caption phrases.

The goal of this project was to explore whether a more local alignment strategy could reduce this ambiguity.

## Project Idea

The original ProLIP framework represents images and text probabilistically, using uncertainty-aware embeddings to better handle ambiguity. My extension focuses on the local structure inside each image-text pair.

For each training sample, mmLIP:

1. keeps the image patch embeddings produced by the vision transformer,
2. keeps the token embeddings produced by the text transformer,
3. computes all patch-token dot-product similarities,
4. selects the highest-scoring image patch and text token,
5. uses those selected vectors in a CLIP-style bidirectional contrastive loss.

This makes the training signal focus on the most semantically meaningful local correspondence instead of relying only on a pooled global representation.

## What I Implemented

The main changes are in:

- `src/prolip/clip_loss.py`: implementation of the `mmLIP` loss.
- `src/prolip/model.py`: model path updated to expose token-level image and text features.
- `src/prolip/transformer.py`: transformer outputs adapted to return token embeddings.
- `src/prolip_train/train.py`: training loop modified to call the mmLIP loss on token features.
- `src/prolip_train/params.py`: added CLI flags such as `--mmlip` and `--num-heads-text`.
- `scripts/run_debug.sh`: example training command used for the project.
- `mmlip_prolip_plot_results/`: notebooks and CSV files used to analyze training loss.
- `PDS_report_mmLIP[38].pdf`: full project report with motivation, method, experiments, and references.

The loss implementation computes a similarity tensor with shape `[batch, image_tokens, text_tokens]`, selects the best local pair per sample, then builds the full `[batch, batch]` contrastive logits from those selected vectors.

## Method Summary

Given image token embeddings:

```text
F in R^(B x T x D)
```

and text token embeddings:

```text
G in R^(B x L x D)
```

mmLIP computes:

```text
S_i,p,t = <F_i,p, G_i,t>
```

For each sample `i`, it selects:

```text
(p*, t*) = argmax S_i,p,t
```

The selected image vector and text vector are then used to build image-to-text and text-to-image logits:

```text
logits_i2t = exp(logit_scale) * V W^T
logits_t2i = logits_i2t^T
```

The final objective is the average of both cross-entropy losses:

```text
L_mmLIP = 0.5 * (L_i2t + L_t2i)
```

## Experimental Findings

The experiments in the report show that mmLIP training was stable and learned meaningful local alignments.

Key observations:

- The training loss dropped from an initial baseline near `log(batch_size)` to below `1`.
- The average loss decreased from about `1.74` at epoch 0 to about `0.25` by epoch 2.
- The selected patch and token indices covered diverse positions instead of collapsing to the same patch or end-of-text token.
- Compared with a CLIP-style baseline, mmLIP showed faster early convergence in the training curves.

These results suggest that local patch-token selection can provide a useful training signal for multiplicity-aware image-text learning.

## Repository Structure

```text
.
+-- PDS_report_mmLIP[38].pdf        # Full EPFL project report
+-- README.md                       # Project overview
+-- requirements.txt                # Core package requirements
+-- requirements-training.txt       # Extra training requirements
+-- setup.py                        # Python package setup
+-- scripts/                        # Training scripts
+-- logs/                           # Training logs and parameter snapshots
+-- mmlip_prolip_plot_results/      # Loss CSVs and analysis notebook
+-- src/
    +-- prolip/                     # Model, transformer, tokenizer, losses
    +-- prolip_train/               # Training and evaluation pipeline
    +-- analysis/                   # Analysis utilities
```

## Installation

Create a Python environment and install the package locally:

```bash
pip install -r requirements.txt
pip install -r requirements-training.txt
pip install -e .
```

This project was developed for GPU training and uses the ProLIP/open_clip training stack. Full-scale training expects access to WebDataset-format image-text data and a CUDA environment.

## Example Training Command

The project can be launched through the training entry point:

```bash
python -m prolip_train.main \
  --name MMlipTRAINING \
  --train-data '/path/to/laion400m-data/{00000..41407}.tar' \
  --val-data '/path/to/laion400m-data/{00000..00010}.tar' \
  --dataset-type webdataset \
  --model ViT-B-16-ProLIP-long \
  --batch-size 256 \
  --epochs 10 \
  --lr 3e-5 \
  --precision amp_bf16 \
  --gather-with-grad \
  --force-image-size 224 \
  --grad-checkpointing \
  --mmlip \
  --num-heads-text 0
```

See `scripts/run_debug.sh` for the command used during development.

## Skills Demonstrated

- Reading and extending an existing research codebase.
- Implementing a custom PyTorch loss for multimodal contrastive learning.
- Working with transformer token-level representations.
- Modifying a distributed training pipeline.
- Running and analyzing large-scale vision-language experiments.
- Comparing training behavior against a CLIP-style baseline.
- Writing a research report with mathematical formulation and experimental analysis.

## Limitations and Future Work

This project focused mainly on training dynamics and loss behavior. Strong next steps would be:

- visualize learned patch-token alignments as heatmaps,
- evaluate downstream image-text retrieval performance,
- evaluate zero-shot classification performance,
- analyze high-loss samples and noisy examples,
- compare different patch-token selection strategies,
- tune batch size, learning rate, and token-window hyperparameters.

## Acknowledgements

This project builds on the official ProLIP implementation and the open_clip training code. The original ProLIP work is:

```bibtex
@inproceedings{chun2025prolip,
    title={Probabilistic Language-Image Pre-Training},
    author={Chun, Sanghyuk and Kim, Wonjae and Park, Song and Yun, Sangdoo},
    year={2025},
    booktitle={International Conference on Learning Representations (ICLR)}
}
```

Original ProLIP repository: https://github.com/naver-ai/prolip
