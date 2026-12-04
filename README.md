# AuroraWorld: Structured 4D World Modeling for Exo-to-Ego Video Generation in Robot Manipulation

**Hao Xue** · **Peng-Fei Zhang** · **Ying Cheng** · **Lanyun Zhu** · **Lei Zhu** · **Heng Tao Shen**

* **Paper:** [arXiv](https://arxiv.org/abs/2611.00177) · [PDF](https://arxiv.org/pdf/2611.00177)

## Overview

**AuroraWorld** is a structured 4D world model that synthesizes egocentric (wrist-camera) manipulation videos from sparse exocentric observations.

<div align="center">
  <img src="images/fig2.png" alt="AuroraWorld framework" width="100%">
</div>

It models the underlying embodied world through three complementary components: **spatial geometry**, **motion-stabilized temporal anchors**, and **robot motion trajectories**. These components guide video generation through sparse keyframe conditioning and **spatial-motion-aware structured noise initialization**, improving geometric consistency, temporal coherence, and the fidelity of robot-object interactions.

Experiments on **DROID**, **RLBench**, and the real-world **ARX X5** robot demonstrate improvements in exo-to-ego video generation and downstream visuomotor policy learning, highlighting AuroraWorld's potential as a data engine for robot manipulation.

## Quick Start

### 1. Install

```bash
cd AuroraWorld
conda env create -f environments/idm/environment.yml
conda env create -f environments/studio/environment.yml
```

The reference environments use Python 3.10 + PyTorch 2.6 for IDM and Python
3.11 + PyTorch 2.8 for LagerNVS/Wan. A CUDA GPU with bf16 support is required;
the full pipeline has been validated on one 32 GB RTX 5090. If the environments
already have the dependencies, install this repository in each with
`python -m pip install -e . --no-deps --no-build-isolation`.

### 2. Obtain the models

Download the [AuroraWorld DROID inference weights](https://huggingface.co/xuex1aoha0/AuroraWorld_Droid)
into a local directory, for example:

```bash
conda run -n studio hf download xuex1aoha0/AuroraWorld_Droid \
  --local-dir auroraworld-weights
```

Obtain the upstream
[Wan2.1-Fun-V1.1-1.3B-InP](https://modelscope.cn/models/PAI/Wan2.1-Fun-V1.1-1.3B-InP)
base model separately and place its files in
`models/Wan2.1-Fun-V1.1-1.3B-InP/`, or pass its actual directory to
`--wan-model`. The AuroraWorld weight directory contains:

```text
auroraworld-weights/
├── idm/
│   ├── config.json
│   └── model.safetensors
├── lagernvs_hybrid.pt
├── auroraworld_world.safetensors
├── stat_state_pose_quat_8d.json
├── stat_state_pose_7d.json
└── droid_virtual_wrist_calibration.json
```

IDM also initializes its SigLIP2 backbone and image processor from
`google/siglip2-large-patch16-256`. Cache that model once before inference:

```bash
conda run -n studio hf download google/siglip2-large-patch16-256
```

AuroraWorld and Wan weights are read from the local directories above. After
caching SigLIP2, set `HF_HUB_OFFLINE=1` to run without network access.

### 3. Prepare DROID datasets

To obtain the complete [DROID Success (High-Quality Extrinsics) dataset](https://huggingface.co/datasets/jnogga/droid_success_high_quality), download it with:

```bash
conda run -n studio hf download jnogga/droid_success_high_quality \
  --repo-type dataset --local-dir datasets/droid_success_high_quality
```

The repository includes three DROID examples for inference in
`examples/episode1/`, `examples/episode2/`, and `examples/episode3/`. Each has
`left.mp4` and `right.mp4` inputs, `sample.json`, measured `cameras.json`, and
`gt_wrist.mp4` for comparison. You can run these examples without downloading the complete dataset.

For other DROID videos, use the [Input Format](#input-format) below.

### 4. Run inference

#### Input Format

Each input is one directory:

```text
inputs/my_clip/
├── left.mp4
├── right.mp4
├── sample.json
└── cameras.json
```

The videos must show the same robot execution, be synchronized, and use fixed
external cameras. The model uses the first 81 frames of longer videos and
repeats the last frame of shorter videos.

`sample.json` gives the video names, task prompt, and source frame rate:

```json
{
  "left_video": "left.mp4",
  "right_video": "right.mp4",
  "prompt": "Move the grey towel to the left",
  "fps": 15
}
```

`cameras.json` has `views.left` and `views.right`. Each view supplies
`intrinsics` as `[fx, fy, cx, cy]` and a 4 x 4 `camera_to_robot` transform.
The three bundled examples contain measured calibration scaled to the
320 x 180 source videos. Supply your own measured calibration for new clips.

The released checkpoints were trained on DROID. Running on different robot
embodiments, camera layouts, or visual domains may degrade output quality.

#### How the Command Runs

The unified launcher executes five stages:

1. Prepare an 81-slot manifest and source-camera table.
2. Predict the quat8 state from the two source videos with IDM.
3. Export the predicted RPY7 state for the world model.
4. Select motion-critical keyframes from the predicted trajectory.
5. Render LagerNVS wrist anchors in memory and generate video with Wan.

Run the first bundled example with:

```bash
conda run -n auroraworld-idm auroraworld inference run \
  --input examples/episode1 \
  --output outputs/inference/episode1 \
  --model-dir auroraworld-weights \
  --wan-model models/Wan2.1-Fun-V1.1-1.3B-InP
```

Replace `episode1` in both paths to run `episode2` or `episode3`. The result is
`outputs/inference/episode1/generated_wrist.mp4`; `result.json` records output paths; `work/` holds predicted
quat8 and RPY7 state arrays and the selected anchor manifest. The rendered
anchor images stay in memory.

## License

This is a mixed-license research repository. AuroraWorld, GR00T-Dreams-derived
IDM, and DiffSynth-derived code use Apache-2.0 terms. LagerNVS-derived code
remains under the FAIR Noncommercial Research License; VGGT files retain their
upstream terms. Read [LICENSE](LICENSE), [NOTICE](NOTICE), and
[`LICENSES/`](LICENSES/) before use.
The model weights and Wan base model are distributed separately under their
respective terms.
The example videos are derived from
[DROID Success (High-Quality Extrinsics)](https://huggingface.co/datasets/jnogga/droid_success_high_quality)
and are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

AuroraWorld builds upon [DROID](https://droid-dataset.github.io/),
[GR00T-Dreams](https://github.com/NVIDIA/GR00T-Dreams),
[LagerNVS](https://github.com/facebookresearch/lagernvs),
[VGGT](https://github.com/facebookresearch/vggt),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and
[Wan2.1-Fun](https://github.com/aigc-apps/VideoX-Fun).

The policy evaluations in the paper use [RLBench](https://github.com/stepjam/RLBench)
with [RVT-2](https://github.com/NVlabs/RVT) and
[π0.5 via OpenPI](https://github.com/Physical-Intelligence/openpi), and
[MOTIF](https://arxiv.org/abs/2602.13764) on the ARX X5 robot.

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{xue2026auroraworld,
  title={AuroraWorld: Structured 4D World Modeling for Exo-to-Ego Video Generation in Robot Manipulation},
  author={Xue, Hao and Zhang, Peng-Fei and Cheng, Ying and Zhu, Lanyun and Zhu, Lei and Shen, Heng Tao},
  journal={arXiv preprint arXiv:2611.00177},
  year={2026}
}
```
