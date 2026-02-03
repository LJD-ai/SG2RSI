import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_mean_pool, GlobalAttention
from torch_geometric.nn.norm import LayerNorm
import math

class FiLMLayer(nn.Module):
    """FiLM layer for modulating features based on context"""

    def __init__(self, context_dim, feature_dim):
        super().__init__()
        # MLP generates gamma and beta from context
        self.generator = nn.Sequential(
            nn.Linear(context_dim, feature_dim * 2),
        )

    def forward(self, features_to_modulate, context):
        # features_to_modulate: [num_nodes, feature_dim]
        # context: [num_nodes, context_dim] (already expanded by batch)

        # Generate gamma and beta, shape: [num_nodes, feature_dim * 2]
        gamma_beta = self.generator(context)

        # Split into two parts
        gamma, beta = torch.chunk(gamma_beta, chunks=2, dim=-1)

        # Apply FiLM transformation
        return gamma * features_to_modulate + beta

class GeometricEncoder(nn.Module):
    """
    Encodes geometric features (coordinates only).

    Workflow:
    1. Normalize coordinates based on image dimensions.
    2. Apply Fourier feature encoding (Positional Encoding) to normalized coordinates.
    3. Project Fourier features through MLP to final embedding dimension.
    """

    def __init__(self, geom_in_dim: int, embed_dim: int, num_freq_bands: int = 64):
        super().__init__()

        self.geom_in_dim = geom_in_dim
        self.embed_dim = embed_dim
        self.num_freq_bands = num_freq_bands

        self.freq_bands = nn.Parameter(
            2.0 ** torch.arange(num_freq_bands) * math.pi, requires_grad=False
        )

        # Fourier encoded dimension
        fourier_dim = self.geom_in_dim * self.num_freq_bands * 2

        self.projection_mlp = nn.Sequential(
            nn.Linear(fourier_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )

    def forward(self, geometric_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            geometric_features (torch.Tensor): [num_nodes, geom_in_dim] coordinate tensor.
            image_size (torch.Tensor): [height, width] tensor.

        Returns:
            torch.Tensor: [num_nodes, embed_dim] encoded features.
        """
        # Coordinate normalization
        norm_factors = torch.tensor([800 - 1, 800 - 1],
                                    device=geometric_features.device, dtype=geometric_features.dtype)
        norm_tensor = norm_factors.repeat(self.geom_in_dim // 2)

        normalized_coords = geometric_features / norm_tensor.unsqueeze(0)

        # Fourier encoding
        proj_coords = normalized_coords.unsqueeze(-1) * self.freq_bands.unsqueeze(0)
        fourier_features = torch.cat([torch.sin(proj_coords), torch.cos(proj_coords)], dim=-1)
        fourier_features = fourier_features.flatten(start_dim=1)

        # MLP projection
        output = self.projection_mlp(fourier_features)

        return output


class SceneGraphEncoder(nn.Module):
    """
    Robust, trainable scene graph encoder (V3).
    - Uses asymmetric semantic encoders to distinguish foreground/background.
    - GNN part uses robust GINEConv.
    - Global feature aggregation: Uses global_mean_pool separately for foreground
      and background node groups to ensure intra-group fairness, then fuses them.
    """

    def __init__(self,
                 semantic_in_dim: int,
                 geom_in_dim: int,
                 hidden_dim: int,
                 num_gnn_layers: int,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Asymmetric input encoding
        self.fg_node_semantic_encoder = nn.Linear(semantic_in_dim, hidden_dim)
        self.alpha_bg = nn.Parameter(torch.tensor(0.2))
        self.bg_node_semantic_encoder = nn.Linear(semantic_in_dim, hidden_dim)
        self.node_geom_encoder = GeometricEncoder(geom_in_dim=geom_in_dim, embed_dim=hidden_dim)
        self.node_combiner = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), LayerNorm(hidden_dim))
        self.edge_semantic_encoder = nn.Sequential(nn.Linear(semantic_in_dim, hidden_dim), nn.ReLU(),
                                                   LayerNorm(hidden_dim))
        self.alpha_global = nn.Parameter(torch.tensor(0.2))
        self.global_context_projection = nn.Linear(semantic_in_dim, hidden_dim)

        self.film_layer = FiLMLayer(context_dim=hidden_dim, feature_dim=hidden_dim)

        # Robust GNN propagation
        self.gnn_layers = nn.ModuleList()
        self.edge_updaters = nn.ModuleList()
        for _ in range(num_gnn_layers):
            gine_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.gnn_layers.append(GINEConv(gine_mlp, train_eps=True, edge_dim=hidden_dim))
            self.edge_updaters.append(
                nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(), LayerNorm(hidden_dim)))

        # "Divide and conquer, fair treatment" global feature aggregation
        self.global_fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            LayerNorm(hidden_dim)
        )

    def _encode_nodes_initial(self, x, x_desc, node_type):
        """
        Encode nodes with asymmetric treatment:
        x: CLIP(label)
        x_desc: CLIP(description)
        """
        fg_mask = (node_type == 1)
        bg_mask = (node_type == 2)

        output_feat = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype)

        # Foreground: direct projection
        if fg_mask.any():
            output_feat[fg_mask] = self.fg_node_semantic_encoder(x[fg_mask])

        # Background: weighted sum then projection (F_bg = x + alpha * x_desc)
        if bg_mask.any():
            bg_combined = x[bg_mask] + self.alpha_bg * x_desc[bg_mask]
            output_feat[bg_mask] = self.bg_node_semantic_encoder(bg_combined)

        return output_feat

    def forward(self, data):
        edge_index, batch, node_type, c_global = data.edge_index, data.batch, data.node_type, data.c_global
        x, geom_attr, edge_attr = data.x, data.geom_attr, data.edge_attr
        x_desc = data.x_desc
        c_global_desc = data.c_global_desc

        # Encode nodes and edges
        node_semantic_feat = self._encode_nodes_initial(x,x_desc, node_type)
        node_geom_feat = self.node_geom_encoder(geom_attr)
        initial_node_feat = self.node_combiner(torch.cat([node_semantic_feat, node_geom_feat], dim=-1))

        global_combined = c_global + self.alpha_global * c_global_desc
        fused_global_context = self.global_context_projection(global_combined)

        context_per_node = fused_global_context[batch]
        h_node = self.film_layer(initial_node_feat, context_per_node)
        e_attr = self.edge_semantic_encoder(edge_attr)

        # GNN propagation (fair for all nodes)
        for i in range(len(self.gnn_layers)):
            # Preserve residual identity - critical to prevent feature degradation with deeper layers
            h_node_identity = h_node
            e_attr_identity = e_attr

            # Node update via GINEConv: aggregate neighbor info (h_j) and edge info (e_ij) to update h_i
            h_node = self.gnn_layers[i](h_node, edge_index, e_attr)
            h_node = h_node + h_node_identity

            # Edge update: re-evaluate edge features using updated node features
            row, col = edge_index
            # Concatenate: source node new features + target node new features + old edge features
            edge_update_input = torch.cat([h_node[row], h_node[col], e_attr], dim=-1)
            e_attr = self.edge_updaters[i](edge_update_input)
            e_attr = e_attr + e_attr_identity

        H_nodes = h_node

        # Global feature aggregation (new robust strategy)
        fg_mask = (node_type == 1)
        bg_mask = (node_type == 2)
        fg_batch = batch[fg_mask]
        bg_batch = batch[bg_mask]

        # Initialize zero vectors for each graph
        h_global_fg = torch.zeros((data.num_graphs, self.hidden_dim), device=x.device, dtype=x.dtype)
        h_global_bg = torch.zeros((data.num_graphs, self.hidden_dim), device=x.device, dtype=x.dtype)

        # Average pooling for foreground nodes if they exist
        if fg_mask.any():
            pooled_fg = global_mean_pool(H_nodes[fg_mask], fg_batch)
            h_global_fg = pooled_fg

        # Average pooling for background nodes if they exist
        if bg_mask.any():
            pooled_bg = global_mean_pool(H_nodes[bg_mask], bg_batch)
            h_global_bg = pooled_bg

        # Fuse "fair" summaries of foreground and background
        combined_global_input = torch.cat([h_global_fg, h_global_bg], dim=-1)
        h_global = self.global_fusion_mlp(combined_global_input)

        return H_nodes, h_global,e_attr