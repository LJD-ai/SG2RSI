import einops
import torch
import torch as th
import torch.nn as nn

from ldm.modules.diffusionmodules.util import (
    zero_module,
)

import torch.nn as nn
from torch import einsum
from einops import rearrange, repeat
from ldm.util import log_txt_as_img, exists, instantiate_from_config

# Helper functions
def default(val, d):
    return val if val is not None else d

def exists(val):
    return val is not None

import torch.nn.functional as F

def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)

class GEGLU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)

class FeedForward(nn.Module):
    def __init__(self, dim, dim_out=None, mult=4, glu=False, dropout=0.):
        super().__init__()
        inner_dim = int(dim * mult)
        project_in = nn.Sequential(
            nn.Linear(dim, inner_dim),
            nn.GELU()
        ) if not glu else GEGLU(dim, inner_dim)

        self.net = nn.Sequential(
            project_in,
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim_out)
        )

    def forward(self, x):
        return self.net(x)


class CorrectCrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        # x: [B, N_q, C_q] (Query)
        # context: [B, N_k, C_k] (Key/Value)
        # mask: [B, N_k] (sequence mask) or [B, N_q, N_k] (attention matrix mask)

        h = self.heads
        # If context is None, perform self-attention
        context = default(context, x)

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        # sim shape: [(b h), N_q, N_k]
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            # Proper handling of sequence mask (e.g., fg_mask)
            # mask shape: [B, N_k]
            # Expand to [(B*h), N_q, N_k]
            mask = rearrange(mask, 'b j -> b () () j')
            mask = mask.repeat(1, h, q.shape[1], 1)
            mask = rearrange(mask, 'b h i j -> (b h) i j')

            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)

class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        # context_dim = default(context_dim, query_dim)

        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, mask=None):
        h = self.heads
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale
        del q, k
        if exists(mask):
            # mask = rearrange(mask, 'b ... -> b () ...')
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) j (c)', h=h ,c=sim.shape[-1])
            sim_copy = sim.clone()
            sim_copy.masked_fill_(~mask, max_neg_value)
            sim = sim_copy

        sim = sim.softmax(dim=-1)
        out = einsum('b i j, b j d -> b i d', sim, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.to_out(out)

class ForegroundHybridMCAA(nn.Module):
    def __init__(self, in_channels, n_heads, d_head, inner_dim=320, context_dim=None):
        super().__init__()
        self.in_channels = in_channels
        self.inner_dim = inner_dim
        self.norm1 = Normalize(in_channels)
        self.norm2 = nn.LayerNorm(inner_dim)
        self.norm3 = nn.LayerNorm(inner_dim)
        self.ffn = FeedForward(dim=inner_dim, dim_out=inner_dim, dropout=0., glu=True)
        self.proj_in = nn.Linear(in_channels, 320)
        self.crossattn = CrossAttention(query_dim=inner_dim, heads=n_heads, dim_head=d_head, context_dim=context_dim)
        self.proj_out = zero_module(nn.Linear(inner_dim, in_channels))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(context_dim + 512, context_dim * 2),  # 768 + 512 -> 1536
            nn.SiLU(),
            nn.Linear(context_dim * 2, context_dim)  # 1536 -> 768
        )
    def forward(self, x, category_control, mask_control, timesteps,node_control, attention_strength=0.2, ts_m=200,semantic_dropout_prob=0.5):
        ts=timesteps[0].item()

        x_in = x
        mask_control = mask_control[0]
        category_control = category_control[0]

        # Semantic dropout: randomly drop category_control during training
        # to force the model to learn from node_control
        if self.training and semantic_dropout_prob > 0:
            B_size = category_control.shape[0]
            keep_prob = 1.0 - semantic_dropout_prob
            mask = torch.bernoulli(torch.full((B_size, 1, 1), keep_prob, device=category_control.device))
            category_control = category_control * mask

        b, c, h, w = x.shape
        _, n, _, _ = mask_control.shape
        x = repeat(x, 'b c h w -> (b n) c h w', n=n)
        mask_control_in = rearrange(mask_control, 'b n h w -> (b n) h w').contiguous().bool()

        concatenated_control = torch.cat([category_control, node_control], dim=-1)
        valid_node_mask = torch.sum(torch.abs(concatenated_control), dim=-1) > 0
        concatenated_valid = concatenated_control[valid_node_mask]
        fused_valid = self.fusion_mlp(concatenated_valid)
        fused_control = torch.zeros_like(category_control)
        fused_control[valid_node_mask] = fused_valid

        fused_control = rearrange(fused_control.unsqueeze(2), 'b n c l -> (b n) c l').contiguous()
        x = rearrange(x, '(b n) c h w -> (b n) (h w) c', b=b, n=n).contiguous()
        x = self.proj_in(x)

        x = self.crossattn(self.norm2(x), fused_control, mask_control_in) + x
        x = self.ffn(self.norm3(x)) + x

        x = self.proj_out(x)
        x = rearrange(x, '(b n) (h w) c -> b n c h w', b=b, n=n, h=h, w=w).contiguous()

        mask_control = mask_control.unsqueeze(2)
        mask_control = mask_control.expand(-1, -1, c, -1, -1)
        x = x * mask_control
        x_sum = x.sum(dim=1)

        gate_mask = (timesteps >= ts_m).float().view(b, 1, 1, 1).type_as(x)
        x_controlled = attention_strength * x_sum + (1 - attention_strength) * x_in

        return gate_mask * x_controlled + (1 - gate_mask) * x_in


class BackgroundHybridMCAA(nn.Module):
    def __init__(self, in_channels, n_heads, d_head, inner_dim=320, context_dim=None):
        super().__init__()
        self.in_channels = in_channels
        self.inner_dim = inner_dim
        self.norm1 = Normalize(in_channels)
        self.norm2 = nn.LayerNorm(inner_dim)
        self.norm3 = nn.LayerNorm(inner_dim)
        self.ffn = FeedForward(dim=inner_dim, dim_out=inner_dim, dropout=0., glu=True)
        self.proj_in = nn.Linear(in_channels, 320)
        self.crossattn = CrossAttention(query_dim=inner_dim, heads=n_heads, dim_head=d_head, context_dim=context_dim)
        self.proj_out = zero_module(nn.Linear(inner_dim, in_channels))

        node_dim = 512
        reasoning_heads = 8
        reasoning_dim_head = 64
        self.background_reasoning_attn = CorrectCrossAttention(
            query_dim=node_dim,
            context_dim=node_dim,
            heads=reasoning_heads,
            dim_head=reasoning_dim_head
        )
        self.reasoning_norm = nn.LayerNorm(node_dim)

        self.fusion_mlp = nn.Sequential(
            nn.Linear(512 + 512, 1024),
            nn.SiLU(),
            nn.Linear(1024, context_dim)  # -> 768
        )

    def forward(self, x, mask_control, h_global, background_node_feature, all_foreground_features, fg_mask, timesteps,
                attention_strength=0.2, ts_m=200):
        ts = timesteps[0].item()
        x_in = x
        mask_control = mask_control
        b, c, h, w = x.shape
        n = 1

        # Background context reasoning via cross-attention
        # Query: background_node_feature [B, 1, 512]
        # Context: all_foreground_features [B, N_fg, 512]
        # Mask: fg_mask [B, N_fg]
        h_bg_contextual_raw = self.background_reasoning_attn(
            x=background_node_feature,
            context=all_foreground_features,
            mask=fg_mask.bool()
        )
        h_bg_enhanced = self.reasoning_norm(h_bg_contextual_raw + background_node_feature)

        h_global_expanded = h_global.unsqueeze(1)
        concatenated_control = torch.cat([h_bg_enhanced, h_global_expanded], dim=-1)
        fused_control = self.fusion_mlp(concatenated_control)

        x = repeat(x, 'b c h w -> (b n) c h w', n=n)
        mask_control_in = rearrange(mask_control, 'b n h w -> (b n) h w').contiguous().bool()

        fused_control = rearrange(fused_control.unsqueeze(2), 'b n c l -> (b n) c l').contiguous()
        x = rearrange(x, '(b n) c h w -> (b n) (h w) c', b=b, n=n).contiguous()
        x = self.proj_in(x)
        x = self.crossattn(self.norm2(x), fused_control, mask_control_in) + x
        x = self.ffn(self.norm3(x)) + x

        x = self.proj_out(x)
        x = rearrange(x, '(b n) (h w) c -> b n c h w', b=b, n=n, h=h, w=w).contiguous()

        mask_control = mask_control.unsqueeze(2)
        mask_control = mask_control.expand(-1, -1, c, -1, -1)
        x = x * mask_control
        x_sum = x.sum(dim=1)
        gate_mask = (timesteps >= ts_m).float().view(b, 1, 1, 1).type_as(x)
        x_controlled = attention_strength * x_sum + (1 - attention_strength) * x_in

        return gate_mask * x_controlled + (1 - gate_mask) * x_in