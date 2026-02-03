import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_batch
import os
from collections import OrderedDict
from bldm.scene_graph_encoder_v3_2 import SceneGraphEncoder
from torch_geometric.utils import to_dense_batch, remove_self_loops, add_self_loops
import numpy as np
from ldm.modules.encoders.modules import FrozenClipImageEmbedder_RoI
import torch.nn.functional as F


class VisualAdapter(nn.Module):
    """
    Visual concept extractor (Branch 1)
    Infers visual attributes (texture, material) from abstract GNN structural features.
    """

    def __init__(self, in_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
            nn.LayerNorm(in_dim)
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)


class ZeroInitFiLM(nn.Module):
    """
    Zero-initialized FiLM injection layer (Branch 2)
    Uses visual features from VisualAdapter to modulate GNN structural features.
    Key: Initial gamma=0, beta=0 ensures output equals input (Identity),
         preserving pre-trained structural information.
    """

    def __init__(self, in_dim):
        super().__init__()
        self.gamma_layer = nn.Linear(in_dim, in_dim)
        self.beta_layer = nn.Linear(in_dim, in_dim)

        # Force zero initialization
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.zeros_(self.gamma_layer.bias)
        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

    def forward(self, x_structure, x_visual):
        # x_structure: Original GNN features
        # x_visual: Output from VisualAdapter
        gamma = self.gamma_layer(x_visual)
        beta = self.beta_layer(x_visual)

        # FiLM formula: (1 + gamma) * x + beta
        return (1.0 + gamma) * x_structure + beta


class VisualProjector(nn.Module):
    """
    Projection layer for loss computation
    Projects student features (512) to match teacher CLIP dimension (1024).
    """

    def __init__(self, in_dim, out_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.SiLU(),
            nn.Linear(in_dim, out_dim)
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)

class SceneGraphConditioner(nn.Module):
    """
    Adapter module that converts padded tensors from DataLoader
    to PyG Batch format for SceneGraphEncoder,
    then transforms encoder outputs to control tokens for U-Net.
    """

    def __init__(self, encoder_config: dict, pretrained_path: str,clip_path: str = "./ckpt/clip/clip-vit-large-patch14/", freeze_encoder: bool = True):
        """
        Args:
            encoder_config (dict): Configuration for initializing SceneGraphEncoder.
                                  e.g., {'semantic_in_dim': 512, 'geom_in_dim': 8, ...}
            unet_dim (int): Expected dimension for U-Net CrossAttention layers.
            pretrained_path (str): Path to pretrained SceneGraphEncoder weights (.pth).
            freeze_encoder (bool): Whether to freeze pretrained encoder weights.
        """
        super().__init__()

        self.scene_graph_encoder = SceneGraphEncoder(**encoder_config)
        self.hidden_dim = self.scene_graph_encoder.hidden_dim

        if not os.path.exists(pretrained_path):
            raise FileNotFoundError(f"Pretrained scene graph encoder weights not found at: {pretrained_path}")

        print(f"Loading pretrained encoder state_dict from: {pretrained_path}")
        original_state_dict = torch.load(pretrained_path, map_location="cpu")
        corrected_state_dict = {k.replace('encoder.', '', 1): v for k, v in original_state_dict.items() if k.startswith('encoder.')}

        self.scene_graph_encoder.load_state_dict(corrected_state_dict)
        print(f"Successfully loaded {len(corrected_state_dict)} weights into SceneGraphEncoder.")

        if freeze_encoder:
            for param in self.scene_graph_encoder.parameters():
                param.requires_grad = False
            self.scene_graph_encoder.eval()
            print("SceneGraphEncoder has been frozen.")

        # FiLM-based structural upgrade with decoupling
        self.visual_adapter = VisualAdapter(in_dim=self.hidden_dim)
        self.film_injector = ZeroInitFiLM(in_dim=self.hidden_dim)
        self.visual_projector = VisualProjector(in_dim=self.hidden_dim, out_dim=1024)

        self.clip_embedder = None
        if clip_path and os.path.exists(clip_path):
            try:
                self.clip_embedder = FrozenClipImageEmbedder_RoI(version=clip_path)
                self.clip_embedder.freeze()
                print(">>> CLIP Teacher Loaded.")
            except Exception as e:
                print(f"Error loading CLIP: {e}")

    def forward(self, node_feat, node_feat_desc, geom_feat, edge_index, edge_attr, node_mask, edge_mask, node_type, c_global, c_global_desc,input_images=None):
        """
        Standard forward signature receiving batch dictionary.
        Returns separated H_nodes, h_global, and mask.
        """
        batch_size = node_feat.shape[0]
        device = node_feat.device

        # Build PyG Batch object
        data_list = []
        valid_batch_indices = []
        for i in range(batch_size):
            num_nodes = int(node_mask[i].sum())
            if num_nodes == 0:
                continue

            valid_batch_indices.append(i)
            num_edges = int(edge_mask[i].sum())

            # Extract single graph data
            nodes_i = node_feat[i, :num_nodes]
            geom_i = geom_feat[i, :num_nodes]
            edge_index_i = edge_index[i, :, :num_edges]
            edge_attr_i = edge_attr[i, :num_edges]
            node_type_i = node_type[i, :num_nodes]
            c_global_i = c_global[i:i + 1]
            nodes_desc_i = node_feat_desc[i, :num_nodes]
            c_global_desc_i = c_global_desc[i:i + 1]

            # Remove old self-loops, then add new ones
            edge_index_i, edge_attr_i = remove_self_loops(edge_index_i, edge_attr_i)
            edge_index_i, edge_attr_i = add_self_loops(edge_index_i, edge_attr_i,
                                                       num_nodes=num_nodes, fill_value='mean')

            data_list.append(Data(x=nodes_i,x_desc=nodes_desc_i,  geom_attr=geom_i, edge_index=edge_index_i,
                                  edge_attr=edge_attr_i, node_type=node_type_i, c_global=c_global_i, c_global_desc=c_global_desc_i))

        # Handle edge case: no valid scene graphs in entire batch
        encoder_output_dim = self.scene_graph_encoder.hidden_dim
        max_nodes = node_feat.shape[1]
        if not data_list:
            zero_loss = torch.tensor(0.0, device=device, requires_grad=True)
            return (torch.zeros(batch_size, max_nodes, encoder_output_dim, device=device),
                    torch.zeros(batch_size, encoder_output_dim, device=device),
                    zero_loss)

        batch_pyg = Batch.from_data_list(data_list).to(device)

        # Call scene graph encoder with gradient cutoff
        with torch.no_grad():
            H_nodes_packed, h_global_packed,_ = self.scene_graph_encoder(batch_pyg)

        # Restore encoder output to padded tensor format
        H_nodes_padded, _ = to_dense_batch(H_nodes_packed, batch=batch_pyg.batch, max_num_nodes=max_nodes)

        # Extract visual features (Visual Branch)
        H_visual = self.visual_adapter(H_nodes_padded)

        # FiLM injection (Modulation)
        H_final_valid = self.film_injector(x_structure=H_nodes_padded, x_visual=H_visual)

        valid_indices_tensor = torch.tensor(valid_batch_indices, device=device, dtype=torch.long)
        current_batch_mask = node_mask[valid_indices_tensor].unsqueeze(-1)

        H_nodes_refined = H_final_valid * current_batch_mask

        # Create final output tensors with original batch size
        final_H_nodes = torch.zeros(batch_size, max_nodes, encoder_output_dim, device=device)
        final_h_global = torch.zeros(batch_size, encoder_output_dim, device=device)

        # Fill valid batch results
        final_H_nodes[valid_indices_tensor] = H_nodes_refined
        final_h_global[valid_indices_tensor] = h_global_packed

        align_loss = torch.tensor(0.0, device=device)

        if input_images is not None and geom_feat is not None and self.clip_embedder is not None:
            input_boxes = geom_feat
            input_images = input_images.permute(0, 3, 1, 2)
            B_img, C_img, H_img, W_img = input_images.shape
            boxes_norm = input_boxes.clone()
            if boxes_norm.max() > 1.1:
                # Scale tensor: [W, H, W, H, W, H, W, H] for 8 coordinates
                scale_tensor = torch.tensor([W_img, H_img] * 4, device=device).view(1, 1, 8)
                boxes_norm = boxes_norm / scale_tensor

            # Teacher (CLIP)
            with torch.no_grad():
                teacher_features = self.clip_embedder(input_images, boxes_norm)

            # Student (Projected Refined Features)
            student_features = self.visual_projector(H_visual)
            teacher_features_valid = teacher_features[valid_indices_tensor]
            valid_mask = node_mask[valid_indices_tensor]

            # Loss Calculation
            student_flat = student_features.reshape(-1, 1024)
            teacher_flat = teacher_features_valid.reshape(-1, 1024)
            mask_flat = valid_mask.reshape(-1)

            cos_sim = F.cosine_similarity(student_flat, teacher_flat, dim=1)
            losses = (1.0 - cos_sim) * mask_flat

            num_valid = mask_flat.sum()
            if num_valid > 0:
                align_loss = losses.sum() / num_valid

        # Return original unprojected features
        return final_H_nodes, final_h_global, align_loss


class FourierEmbedder:
    def __init__(self, num_freqs=64, temperature=100):
        self.num_freqs = num_freqs
        self.temperature = temperature
        self.freq_bands = temperature ** (torch.arange(num_freqs) / num_freqs)

    @torch.no_grad()
    def __call__(self, x, cat_dim=-1):
        out = []
        for freq in self.freq_bands:
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, cat_dim)


class BoxEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, fourier_freqs=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 4

        self.linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )

        self.null_text_feature = torch.nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = torch.nn.Parameter(torch.zeros([self.position_dim]))

    def forward(self, boxes, masks, text_embeddings):
        boxes = boxes[0]
        masks = masks[0]
        text_embeddings = text_embeddings[0]
        B, N, _ = boxes.shape
        masks = masks.unsqueeze(-1)

        xyxy_embedding = self.fourier_embedder(boxes)

        text_null = self.null_text_feature.view(1, 1, -1)
        xyxy_null = self.null_position_feature.view(1, 1, -1)

        text_embeddings = text_embeddings * masks + (1 - masks) * text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * xyxy_null

        objs = self.linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        assert objs.shape == torch.Size([B, N, self.out_dim])
        return objs


def merge_first_two_dims(tensor):
    shape = tensor.shape
    new_shape = (shape[0] * shape[1],) + shape[2:]
    return tensor.reshape(new_shape)


class RBoxEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, fourier_freqs=8):
        super(RBoxEncoder, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.fourier_embedder = FourierEmbedder(num_freqs=fourier_freqs)
        self.position_dim = fourier_freqs * 2 * 8

        self.linears = nn.Sequential(
            nn.Linear(self.in_dim + self.position_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )

        self.null_text_feature = torch.nn.Parameter(torch.zeros([self.in_dim]))
        self.null_position_feature = torch.nn.Parameter(torch.zeros([self.position_dim]))

    def forward(self, boxes, masks, text_embeddings):
        boxes = boxes[0]
        masks = masks[0]
        text_embeddings = text_embeddings[0]

        B, N, _ = boxes.shape
        masks = masks.unsqueeze(-1)

        xyxy_embedding = self.fourier_embedder(boxes)

        text_null = self.null_text_feature.view(1, 1, -1)
        xyxy_null = self.null_position_feature.view(1, 1, -1)

        text_embeddings = text_embeddings * masks + (1 - masks) * text_null
        xyxy_embedding = xyxy_embedding * masks + (1 - masks) * xyxy_null

        objs = self.linears(torch.cat([text_embeddings, xyxy_embedding], dim=-1))
        assert objs.shape == torch.Size([B, N, self.out_dim])
        return objs