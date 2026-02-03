# SG2RSI: Remote Sensing Image Generation via Relational-Geometric Scene Graph

Official PyTorch implementation of **"Remote Sensing Image Generation via Relational-Geometric Scene Graph"** (Under Review).

## Overview

SG2RSI is a novel framework for controllable remote sensing image generation from scene graphs. Unlike conventional layout-to-image methods that treat objects as isolated entities, SG2RSI jointly models semantic relationships and spatial geometry to generate images with both high spatial fidelity and semantic coherence.

### Key Features

- **Relational-Geometric Scene Graph Encoder (RGSGE)**: A dual-stream architecture that decouples geometric layout from relational semantics to resolve feature entanglement
- **Region-Decoupled Masked Attention (RDMA)**: Provides node-specific guidance to distinct visual regions for precise alignment and control
- **DIOR-SG Dataset**: A new scene graph dataset for remote sensing with structured background nodes
- **State-of-the-art Performance**: Superior results on DIOR-SG, STAR, and COCO-Stuff benchmarks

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


### Other Datasets

- **STAR**: Remote sensing scene graph dataset
- **COCO-Stuff**: Natural image dataset with stuff annotations

## Training

### Basic Training

Train SG2RSI on DIOR-SG dataset:

```bash
python main.py \
    --base configs/DIOR-SG.yaml \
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
torchrun --nproc_per_node=2 infer_b.py \
    --config configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml \
    --ckpt ./ckpt/sg2rsi_trained.ckpt \
    --scene_graph_dir ./datasets/DIOR-SG/test/ \
    --output_dir ./outputs/
```

### Single-GPU Inference

```bash
python infer_b.py \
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

