[![arXiv](https://img.shields.io/badge/arXiv-2603.08898-b31b1b.svg?logo=arXiv)](https://arxiv.org/pdf/2603.08898)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-VQS--4K-yellow.svg)](https://huggingface.co/datasets/bf0820/VQS-4K)
[![Model](https://img.shields.io/badge/🤗%20Model-VQ--SAM-yellow.svg)](https://huggingface.co/bf0820/VQ-SAM)
[![License](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)

# Towards Visual Query Segmentation in the Wild

🔮 This repository contains the official dataset and code for our **NeurIPS 2026** paper
[Towards Visual Query Segmentation in the Wild](https://arxiv.org/pdf/2603.08898), which
introduces the task of **visual query segmentation (VQS)**, the large-scale benchmark
**VQS-4K**, and a strong baseline **VQ-SAM**.

[**Towards Visual Query Segmentation in the Wild**](https://arxiv.org/pdf/2603.08898)<br>
Bing Fan\*, Minghao Li\*, Hanzhi Zhang\*, Shaohua Dong, Naga Prudhvi Mareedu,
Xiaoqiong Liu, Weishi Shi, Yunhe Feng, Yan Huang, Heng Fan† (\*Equal contribution &nbsp; †Corresponding author)<br>
Advances in Neural Information Processing Systems (NeurIPS), 2026. <br>
[[`arXiv`](https://arxiv.org/pdf/2603.08898)]

## Illustration of Task

💡 ***One image, one mask, every appearance.***
<br>
![VQS](assets/teaser.png)

**Figure:** Given an untrimmed video and a **visual query** — one image plus a mask of the
target, taken from **outside** that video — VQS asks a model to segment the object in **every
frame where it appears**, and nothing where it does not. Unlike video object segmentation, the
reference never comes from the video itself; unlike visual query localization, the answer is a
set of masks over all appearances rather than a single box on the last one.

| Task | Reference comes from | Returns |
|:----:|:----:|:----:|
| VOS | the video's own first frame | masks |
| VQL | an external image | one box, last appearance only |
| **VQS** | **an external image** | **masks, all appearances** |

**VQS-4K** contains 4,111 videos, 1.3M frames and 222 object categories, and is released on
[Hugging Face](https://huggingface.co/datasets/bf0820/VQS-4K).

## Framework

![VQ-SAM](assets/framework.png)

**Figure:** Architecture of the proposed **VQ-SAM**. Built upon SAM 2, VQ-SAM keeps a query
memory initialised from the visual query and evolves it over `K` stages through a
spatio-temporal transformer block (STTB), mixing in target-specific and background-distractor
cues drawn from the video itself. The full design is described in
[our paper](https://arxiv.org/pdf/2603.08898).

![AMG](assets/amg.png)

**Figure:** The adaptive memory generation (AMG) module, which weights the target and
distractor cues per frame instead of applying them uniformly across the video.

## Implementation

### Dataset Preparation

The dataset is expected under `data/`, organised as follows:

```
data/
└── VQS-4K/
    ├── images/                 # --base_video_dir
    │   └── <sequence_name>/
    │       ├── 00000.jpg       # the visual query image, NOT part of the video
    │       ├── 00001.jpg
    │       └── ...
    └── masks/                  # --input_mask_dir and the ground truth
        └── <sequence_name>/
            ├── 00000.png       # the visual query mask
            ├── 00003.png       # sparse: a missing file means the object is ABSENT
            └── ...
```

VQS-4K is distributed through Hugging Face:

- **VQS-4K**: [images and masks](https://huggingface.co/datasets/bf0820/VQS-4K)

The dataset ships **one tar per sequence**; unpack them in place to rebuild the tree above.
Note that masks are sparse, so an empty prediction on a frame without a ground-truth mask is
correct. Frame `00000` is the visual query rather than a video frame, and is excluded from
all metrics. See the [dataset card](https://huggingface.co/datasets/bf0820/VQS-4K) for
further details.

The official split is provided in `splits/`: `train_t-IoU.txt` (3,289 sequences) and
`test_t-IoU.txt` (822 sequences). All results reported in the paper use this split.

### Model Preparation

All weights live in `checkpoints/`. Two are needed, depending on what you want to run:

- **SAM 2.1 initialisation** (for training): `cd checkpoints && ./download_ckpts.sh`
- **VQ-SAM** (for evaluation): [vqsam_hiera_bplus.pt](https://huggingface.co/bf0820/VQ-SAM)

```shell
python -c "from huggingface_hub import hf_hub_download; \
  hf_hub_download('bf0820/VQ-SAM', 'vqsam_hiera_bplus.pt', local_dir='checkpoints')"
```

### Requirements

Verified with Python 3.10.13, torch 2.5.1+cu124 on 4× RTX A6000.

```shell
conda create -y -n vqsam python=3.10.13 && conda activate vqsam
pip3 install --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
pip3 install -r requirements.txt
pip3 install -e .
```

All commands must be run from the repository root. Scripts in `tools/` and `training/` put
their own directory on `sys.path`, so with another `sam2` installed the import can silently
resolve to it. Check with `python -c "import sam2; print(sam2.__file__)"`; if it points
elsewhere, prefix commands with `PYTHONPATH=$(pwd)`.

### Training

```shell
# train VQ-SAM on VQS-4K
python3 training/train.py \
    -c configs/sam2.1_training/sam2.1_hiera_b+_DAM_AdaptiveGate_Jan28.yaml \
    --use-cluster 0 --num-gpus 4
```

Note that Hydra resolves `-c` inside the `sam2` package, so the path starts with `configs/`
and not `sam2/configs/`. Data paths live in the config's `dataset:` block and default to
`./data/VQS-4K`. Outputs are written to `sam2_logs/<experiment>/`. The configuration files for
all experiments are placed in `sam2/configs/sam2.1_training`, and the fully resolved configs
from the reported runs are in `configs_repro/`.

### Evaluation

```shell
# inference on the VQS-4K test set
python3 tools/test_video_segmentation.py \
    --sam2_cfg sam2/configs/sam2.1_training/sam2.1_hiera_b+_DAM_AdaptiveGate_Jan28.yaml \
    --sam2_checkpoint checkpoints/vqsam_hiera_bplus.pt \
    --base_video_dir ./data/VQS-4K/images \
    --input_mask_dir ./data/VQS-4K/masks \
    --video_list_file ./splits/test_t-IoU.txt \
    --output_mask_dir ./outputs/predictions \
    --num_frames_per_segment 8

# compute the official metrics
bash eval/scripts/run_metrics.sh \
    --gt-folder ./data/VQS-4K/masks \
    --pred-folder ./outputs/predictions \
    --video-list ./splits/test_t-IoU.txt \
    --output results.json
```

The inference segment length must match the training clip length. `Rec` is the percentage of
ground-truth frames whose mask IoU exceeds 0.5, counted over **every** GT frame, so a frame
the method skipped is a miss rather than an excluded sample; `Succ` is measured at IoU 0.2.
Neither aggregates across thresholds.
See [`eval/METRICS.md`](eval/METRICS.md) for the full mapping from script keys to paper names.

### Pretrained Model Weights

| Model | Backbone | Resolution | Frames | url | mSTIoU / mTIoU / Succ |
|:----:|:----:|:----:|:----:|:----:|:----:|
| VQ-SAM | Hiera-B+ | 768 | 8 | [Hugging Face](https://huggingface.co/bf0820/VQ-SAM) | 26.0 / 29.6 / 42.1 |

## Experiments

🎏 VQ-SAM against representative methods from both neighbouring tasks on the **VQS-4K**
test set. The best result in each column is in **bold**, with the gain over the strongest
competitor shown in <sub>(parentheses)</sub>. The full comparison against all ten methods is
reported in [our paper](https://arxiv.org/pdf/2603.08898).

### Results on VQS-4K

| Method | mSTIoU | mSTIoU<sub>50</sub> | mSTIoU<sub>75</sub> | mTIoU | mTIoU<sub>50</sub> | mTIoU<sub>75</sub> | Rec | Succ | FPS |
|----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| SAM 2 <sub>[ICLR'2025]</sub> | 12.9 | 10.6 | 5.2 | 13.0 | 8.3 | 4.6 | 26.7 | 26.3 | 22 |
| SAM 3 <sub>[ICLR'2026]</sub> | 13.3 | 10.9 | 5.4 | 14.1 | 9.5 | 5.2 | 27.7 | 26.6 | 15 |
| SAM2Long <sub>[ICCV'2025]</sub> | 18.6 | 16.5 | 8.2 | 24.4 | 20.6 | 11.2 | 38.6 | 32.5 | 19 |
| REN <sub>[NeurIPS'2025]</sub> | 16.8 | 17.7 | 8.9 | 23.6 | 19.8 | 9.5 | 34.8 | 30.5 | 12 |
| **VQ-SAM (ours)** | **26.0** <sub>(+7.4)</sub> | **23.8** <sub>(+6.1)</sub> | **12.7** <sub>(+3.8)</sub> | **29.6** <sub>(+5.2)</sub> | **26.8** <sub>(+6.2)</sub> | **14.4** <sub>(+3.2)</sub> | **43.6** <sub>(+5.0)</sub> | **42.1** <sub>(+9.6)</sub> | 29 |

Running `eval/` on the released VQ-SAM predictions reproduces all eight accuracy columns of
this table.

## Acknowledgement

VQ-SAM is built on [SAM 2](https://github.com/facebookresearch/sam2), whose code this
repository extends, and our metrics follow the Ego4D VQ2D protocol. We are grateful to both.
VQS-4K would not exist without the annotators and volunteers who inspected and refined every
sequence.

## Citation

⭐ If VQS-4K or VQ-SAM is useful in your research, please cite:

```bibtex
@inproceedings{fan2026vqs,
  title     = {Towards Visual Query Segmentation in the Wild},
  author    = {Fan, Bing and Li, Minghao and Zhang, Hanzhi and Dong, Shaohua and
               Mareedu, Naga Prudhvi and Liu, Xiaoqiong and Shi, Weishi and
               Feng, Yunhe and Huang, Yan and Fan, Heng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
