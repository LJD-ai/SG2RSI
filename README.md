# SG2RSI: Remote Sensing Image Generation via Relational-Geometric Scene Graph

Official PyTorch implementation of **"Remote Sensing Image Generation via Relational-Geometric Scene Graph"** (Under Review).

## Overview

SG2RSI is a novel framework for controllable remote sensing image generation from scene graphs. Unlike conventional layout-to-image methods that treat objects as isolated entities, SG2RSI jointly models semantic relationships and spatial geometry to generate images with both high spatial fidelity and semantic coherence.

### Key Features

- **Relational-Geometric Scene Graph Encoder (RGSGE)**: A dual-stream architecture that decouples geometric layout from relational semantics to resolve feature entanglement
- **Region-Decoupled Masked Attention (RDMA)**: Provides node-specific guidance to distinct visual regions for precise alignment and control
- **DIOR-SG Dataset**: A new scene graph dataset for remote sensing with structured background nodes
- **State-of-the-art Performance**: Superior results on DIOR-SG, STAR, and COCO-Stuff benchmarks

## Architecture

The framework consists of three main components:

1. **Relational-Geometric Scene Graph Encoder (RGSGE)**
   - Geometric Stream: Encodes absolute spatial and semantic properties using CLIP text encoder and Fourier encoding
   - Relational Stream: Captures contextual dependencies through Graph Neural Networks (GNN)
   - Instance-aware Visual Alignment (IVA): Grounds structural embeddings into visual domain

2. **Region-Decoupled Masked Attention (RDMA)**
   - Sequentially updates background and foreground regions
   - Provides precise spatial control through masked cross-attention
   - Ensures semantic coherence across the entire scene

3. **Diffusion Process**
   - Built on Latent Diffusion Model (LDM)
   - Dual cross-attention for global text and geometric conditions
   - Trained with denoising objective and visual alignment constraint

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.12.0
- CUDA >= 11.3 (for GPU support)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/SG2RSI.git
cd SG2RSI

# Create conda environment
conda create -n sg2rsi python=3.8
conda activate sg2rsi

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install -r requirements.txt
```

## Dataset Preparation

### DIOR-SG Dataset

DIOR-SG is built on the DIOR dataset with scene graph annotations including structured background nodes.

**Dataset Statistics:**
- 23,097 images (800×800)
- 148,680 objects (20 foreground categories)
- 29 background categories
- 1,223,255 relationships (24 relationship types)
- 6.44 objects per image
- 52.96 relations per image

**Download and Setup:**

1. Download the DIOR-SG dataset (will be available upon publication)
2. Organize the data structure as follows:

```
/project/
├── datasets/
│   └── DIOR-SG/
│       ├── raw/
│       │   ├── jsons/
│       │   │   ├── train/
│       │   │   ├── val/
│       │   │   └── test/
│       │   ├── fg_node_vocab.json
│       │   ├── fg_node_embeddings.pt
│       │   ├── bg_node_vocab.json
│       │   ├── bg_node_embeddings.pt
│       │   ├── global_vocab.json
│       │   ├── global_embeddings.pt
│       │   ├── relation_vocab.json
│       │   └── relation_embeddings.pt
│       └── processed/  # Will be generated automatically
```

3. Run the preprocessing script:

```bash
python build_hybrid_artifacts_v2.py
```

### Other Datasets

- **STAR**: Remote sensing scene graph dataset
- **COCO-Stuff**: Natural image dataset with stuff annotations

## Training

### Basic Training

Train SG2RSI on DIOR-SG dataset:

```bash
python main.py \
    --base configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml \
    -t \
    --pw ./ckpt/sd15_ini_r_with_sg_v2.ckpt
```

### Training Configuration

Key parameters in the config file (`configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml`):

- `base_learning_rate`: Initial learning rate (default: 1e-5)
- `batch_size`: Batch size per GPU
- `max_epochs`: Maximum training epochs (default: 100)
- `save_freq`: Checkpoint saving frequency

### Pre-trained Weights

Pre-trained weights will be available upon publication.

Place weights in `./ckpt/` directory.

## Inference

### Multi-GPU Inference

Generate images using trained model:

```bash
torchrun --nproc_per_node=2 inference.py \
    --config configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml \
    --ckpt ./ckpt/sg2rsi_trained.ckpt \
    --scene_graph_dir ./datasets/DIOR-SG/test/ \
    --output_dir ./outputs/
```

### Single-GPU Inference

```bash
python inference.py \
    --config configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml \
    --ckpt ./ckpt/sg2rsi_trained.ckpt \
    --scene_graph_dir ./datasets/DIOR-SG/test/ \
    --output_dir ./outputs/
```

### Inference Options

- `--num_samples`: Number of images to generate per scene graph (default: 1)
- `--ddim_steps`: Number of DDIM sampling steps (default: 50)
- `--scale`: Classifier-free guidance scale (default: 7.5)
- `--seed`: Random seed for reproducibility

## Scene Graph Editing

SG2RSI supports fine-grained scene graph editing:

```python
from modules.sg2rsi import SG2RSI

# Load model
model = SG2RSI.load_from_checkpoint("./ckpt/sg2rsi_trained.ckpt")

# Edit scene graph
scene_graph = load_scene_graph("example.json")

# Add a node
scene_graph.add_node(node_type="vehicle", bbox=[x1, y1, x2, y2, x3, y3, x4, y4])

# Remove a node
scene_graph.remove_node(node_id="node_5")

# Change background
scene_graph.set_background("urban road")

# Generate image
image = model.generate(scene_graph)
```

## Evaluation

### Metrics

Evaluate generated images using multiple metrics:

```bash
python evaluate.py \
    --real_dir ./datasets/DIOR-SG/test/images/ \
    --fake_dir ./outputs/ \
    --metrics fid yolo_score clip_score
```

Supported metrics:
- **FID**: Fréchet Inception Distance (image quality)
- **IS**: Inception Score (for COCO-Stuff)
- **YOLOScore**: Spatial alignment (mAP@50, mAP@50-95)
- **CLIPScore**: Semantic consistency (Global, Local)

### Results on DIOR-SG

| Method | FID↓ | YOLOScore↑ (mAP₅₀) | YOLOScore↑ (mAP₅₀₋₉₅) | CLIPScore↑ (Global) | CLIPScore↑ (Local) |
|--------|------|--------------------|-----------------------|---------------------|-------------------|
| SGDiff | 27.02 | 5.91 | 1.62 | 21.98 | 17.69 |
| GLIGEN | 33.24 | 44.31 | 27.82 | 18.56 | 17.19 |
| AeroGen | 34.33 | 51.74 | 33.71 | 22.37 | 18.37 |
| CC-Diff++ | 28.79 | 51.24 | 33.93 | 24.65 | 18.89 |
| DiffuseSG | 26.05 | 14.53 | 3.29 | 23.82 | 18.03 |
| **SG2RSI (Ours)** | **25.46** | **54.15** | **34.66** | **25.58** | **18.83** |

### Downstream Object Detection

Train Faster R-CNN with augmented data:

```bash
python train_detector.py \
    --real_data ./datasets/DIOR-SG/train/ \
    --synthetic_data ./outputs/train_augmented/ \
    --output_dir ./detector_output/
```

**Results**: +2.07% mAP improvement on DIOR-SG

## Project Structure

```
SG2RSI/
├── configs/                    # Configuration files
│   └── stable-diffusion/
│       └── dual/
│           └── v1-finetune-DIOR-R.yaml
├── ldm/                        # Latent Diffusion Model components
│   ├── models/
│   │   ├── diffusion/         # Diffusion models (DDIM, DDPM)
│   │   └── autoencoder.py
│   ├── modules/
│   │   ├── attention.py
│   │   ├── attention_dual.py
│   │   └── diffusionmodules/
│   └── util.py
├── modules/                    # Core SG2RSI modules
│   ├── scene_graph_encoder.py  # RGSGE implementation
│   ├── scene_graph_conditioner.py
│   ├── rdma.py                 # Region-Decoupled Masked Attention
│   ├── sg2rsi.py               # Main model
│   └── utils.py
├── src/
│   └── datasets/               # Dataset classes
│       ├── rs_dataset.py       # Main dataset class
│       ├── new_dataset.py
│       └── new_dataset_test.py
├── main.py                     # Training script
├── inference.py                # Inference script
├── infer_b_v2.py              # Alternative inference script
├── infer_b_v3.py              # Alternative inference script
├── prepare_weight_r.py         # Weight preparation utility
└── evaluate.py                 # Evaluation script
```

## Key Implementation Details

### Relational-Geometric Scene Graph Encoder

The RGSGE uses a dual-stream architecture:

```python
# Geometric Stream
h_geo = Linear([FourierEncoding(bbox); CLIP(category)])

# Relational Stream
h_rel = GNN(nodes, edges)  # Multi-layer message passing

# Instance-aware Visual Alignment
h_iva = (1 + γ) ⊙ h_rel + β  # FiLM modulation
```

### Region-Decoupled Masked Attention

```python
# Background update
Z' = Z ⊙ (1 - M_bg) + Attention(Z, h_bg, h_bg) ⊙ M_bg

# Foreground updates
Z_out = Z' ⊙ (1 - ΣM_i) + Σ(Attention(Z', h_i, h_i) ⊙ M_i)
```

### Loss Function

```python
L = E[||ε - ε_θ(z_t, t, h_t, H_iva)||²] + γ * L_IVA

where L_IVA = E[1 - cos(Proj(h_vis), v_roi)]
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{anonymous2026sg2rsi,
  title={Remote Sensing Image Generation via Relational-Geometric Scene Graph},
  author={Anonymous},
  journal={Under Review},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

This work is built upon:
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion)
- [Latent Diffusion Models](https://github.com/CompVis/latent-diffusion)
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)

## Contact

For questions and feedback, please open an issue on GitHub.

## Dataset and Code Availability

The DIOR-SG dataset and complete code will be made publicly available upon paper acceptance.

---

**Status**: Under Review

