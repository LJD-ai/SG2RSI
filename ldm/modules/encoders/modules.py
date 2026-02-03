import torch
import torch.nn as nn
from functools import partial
import clip
from einops import rearrange, repeat
from transformers import CLIPTokenizer, CLIPTextModel, CLIPVisionModel, CLIPConfig
from transformers import CLIPFeatureExtractor as CLIPImageProcessor
import kornia
import os
from ldm.modules.x_transformer import Encoder, TransformerWrapper
import torchvision.ops as ops
class AbstractEncoder(nn.Module):
    def __init__(self):
        super().__init__()

    def encode(self, *args, **kwargs):
        raise NotImplementedError



class ClassEmbedder(nn.Module):
    def __init__(self, embed_dim, n_classes=1000, key='class'):
        super().__init__()
        self.key = key
        self.embedding = nn.Embedding(n_classes, embed_dim)

    def forward(self, batch, key=None):
        if key is None:
            key = self.key
        # this is for use in crossattn
        c = batch[key][:, None]
        c = self.embedding(c)
        return c


class TransformerEmbedder(AbstractEncoder):
    """Some transformer encoder layers"""
    def __init__(self, n_embed, n_layer, vocab_size, max_seq_len=77, device="cuda"):
        super().__init__()
        self.device = device
        self.transformer = TransformerWrapper(num_tokens=vocab_size, max_seq_len=max_seq_len,
                                              attn_layers=Encoder(dim=n_embed, depth=n_layer))

    def forward(self, tokens):
        tokens = tokens.to(self.device)  # meh
        z = self.transformer(tokens, return_embeddings=True)
        return z

    def encode(self, x):
        return self(x)


class BERTTokenizer(AbstractEncoder):
    """ Uses a pretrained BERT tokenizer by huggingface. Vocab size: 30522 (?)"""
    def __init__(self, device="cuda", vq_interface=True, max_length=77):
        super().__init__()
        from transformers import BertTokenizerFast  # TODO: add to reuquirements
        self.tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        self.device = device
        self.vq_interface = vq_interface
        self.max_length = max_length

    def forward(self, text):
        batch_encoding = self.tokenizer(text, truncation=True, max_length=self.max_length, return_length=True,
                                        return_overflowing_tokens=False, padding="max_length", return_tensors="pt")
        tokens = batch_encoding["input_ids"].to(self.device)
        return tokens

    @torch.no_grad()
    def encode(self, text):
        tokens = self(text)
        if not self.vq_interface:
            return tokens
        return None, None, [None, None, tokens]

    def decode(self, text):
        return text


class BERTEmbedder(AbstractEncoder):
    """Uses the BERT tokenizr model and add some transformer encoder layers"""
    def __init__(self, n_embed, n_layer, vocab_size=30522, max_seq_len=77,
                 device="cuda",use_tokenizer=True, embedding_dropout=0.0):
        super().__init__()
        self.use_tknz_fn = use_tokenizer
        if self.use_tknz_fn:
            self.tknz_fn = BERTTokenizer(vq_interface=False, max_length=max_seq_len)
        self.device = device
        self.transformer = TransformerWrapper(num_tokens=vocab_size, max_seq_len=max_seq_len,
                                              attn_layers=Encoder(dim=n_embed, depth=n_layer),
                                              emb_dropout=embedding_dropout)

    def forward(self, text):
        if self.use_tknz_fn:
            tokens = self.tknz_fn(text)#.to(self.device)
        else:
            tokens = text
        z = self.transformer(tokens, return_embeddings=True)
        return z

    def encode(self, text):
        # output of length 77
        return self(text)


class SpatialRescaler(nn.Module):
    def __init__(self,
                 n_stages=1,
                 method='bilinear',
                 multiplier=0.5,
                 in_channels=3,
                 out_channels=None,
                 bias=False):
        super().__init__()
        self.n_stages = n_stages
        assert self.n_stages >= 0
        assert method in ['nearest','linear','bilinear','trilinear','bicubic','area']
        self.multiplier = multiplier
        self.interpolator = partial(torch.nn.functional.interpolate, mode=method)
        self.remap_output = out_channels is not None
        if self.remap_output:
            print(f'Spatial Rescaler mapping from {in_channels} to {out_channels} channels after resizing.')
            self.channel_mapper = nn.Conv2d(in_channels,out_channels,1,bias=bias)

    def forward(self,x):
        for stage in range(self.n_stages):
            x = self.interpolator(x, scale_factor=self.multiplier)


        if self.remap_output:
            x = self.channel_mapper(x)
        return x

    def encode(self, x):
        return self(x)

class FrozenCLIPEmbedder(AbstractEncoder):
    """Uses the CLIP transformer encoder for text (from Hugging Face)"""
    def __init__(self, version="./ckpt/clip/clip-vit-large-patch14/", device="cuda", max_length=77):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(version)
        self.transformer = CLIPTextModel.from_pretrained(version)
        self.device = device
        self.max_length = max_length
        self.freeze()

    def freeze(self):
        self.transformer = self.transformer.eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, text):
        batch_encoding = self.tokenizer(text, truncation=True, max_length=self.max_length, return_length=True,
                                        return_overflowing_tokens=False, padding="max_length", return_tensors="pt")
        tokens = batch_encoding["input_ids"].to(self.device)
        outputs = self.transformer(input_ids=tokens)

        z = outputs.last_hidden_state
        return z

    def encode(self, text):
        return self(text)


class FrozenCLIPTextEmbedder(nn.Module):
    """
    Uses the CLIP transformer encoder for text.
    """
    def __init__(self, version='ViT-L/14', device="cuda", max_length=77, n_repeat=1, normalize=True):
        super().__init__()
        self.model, _ = clip.load(version, jit=False, device="cpu")
        self.device = device
        self.max_length = max_length
        self.n_repeat = n_repeat
        self.normalize = normalize

    def freeze(self):
        self.model = self.model.eval()
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, text):
        tokens = clip.tokenize(text).to(self.device)
        z = self.model.encode_text(tokens)
        if self.normalize:
            z = z / torch.linalg.norm(z, dim=1, keepdim=True)
        return z

    def encode(self, text):
        z = self(text)
        if z.ndim==2:
            z = z[:, None, :]
        z = repeat(z, 'b 1 d -> b k d', k=self.n_repeat)
        return z


class FrozenClipImageEmbedder_RoI(nn.Module):
    """
    Uses the CLIP Vision Transformer for images (RoI support).
    Strictly follows the FrozenCLIPEmbedder design pattern.
    """

    def __init__(self, version="./ckpt/clip/clip-vit-large-patch14/", device="cuda", antialias=False):
        super().__init__()

        # Path check
        if not os.path.exists(version):
            version = os.path.abspath(version)
        if not os.path.exists(version):
            raise FileNotFoundError(f"Model path not found: {version}")

        print(f"Loading CLIP from: {version}")

        # Load Processor and Model
        self.processor = CLIPImageProcessor.from_pretrained(version, local_files_only=True)
        self.transformer = CLIPVisionModel.from_pretrained(version, local_files_only=True)

        self.device = device
        self.antialias = antialias

        self.setup_preprocessing()

        # Freeze model
        self.freeze()
        self.to(device)

    def freeze(self):
        self.transformer = self.transformer.eval()
        for param in self.parameters():
            param.requires_grad = False

    def setup_preprocessing(self):
        """
        Read configuration from self.processor and register as buffer
        """
        if hasattr(self.processor, 'crop_size'):
            val = self.processor.crop_size
            if isinstance(val, dict):
                size = val.get('height', 224)
            else:
                size = val  # int
        elif hasattr(self.processor, 'size'):
            val = self.processor.size
            if isinstance(val, dict):
                size = val.get('height', 224)
            else:
                size = val
        else:
            size = 224  # Fallback

        self.target_resolution = (size, size)

        # Default CLIP parameters
        default_mean = [0.48145466, 0.4578275, 0.40821073]
        default_std = [0.26862954, 0.26130258, 0.27577711]

        image_mean = getattr(self.processor, 'image_mean', default_mean)
        image_std = getattr(self.processor, 'image_std', default_std)

        # Register as buffer
        self.register_buffer('mean', torch.Tensor(image_mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.Tensor(image_std).view(1, 3, 1, 1))

    def preprocess(self, x):
        x = kornia.geometry.resize(x, self.target_resolution,
                                   interpolation='bicubic', align_corners=True,
                                   antialias=self.antialias)
        # [-1, 1] -> [0, 1]
        x = (x + 1.) / 2.

        # Normalize
        x = (x - self.mean) / self.std
        return x

    def forward(self, images, boxes):
        """
        images: [B, 3, H, W]
        boxes:  [B, N, 4]
        """
        x_coords = boxes[:, :, 0::2]
        y_coords = boxes[:, :, 1::2]

        # Calculate bounding rectangle
        x_min, _ = x_coords.min(dim=2)
        y_min, _ = y_coords.min(dim=2)
        x_max, _ = x_coords.max(dim=2)
        y_max, _ = y_coords.max(dim=2)

        boxes = torch.stack([x_min, y_min, x_max, y_max], dim=2)

        # Preprocess
        x = self.preprocess(images)

        # Extract features
        outputs = self.transformer(pixel_values=x)
        last_hidden_state = outputs.last_hidden_state

        # Remove CLS token
        patch_tokens = last_hidden_state[:, 1:, :]

        # Reshape -> Feature Map
        B, L, Dim = patch_tokens.shape
        Grid = int(L ** 0.5)
        feature_map = patch_tokens.permute(0, 2, 1).reshape(B, Dim, Grid, Grid)

        # RoI Align
        H_map, W_map = feature_map.shape[-2], feature_map.shape[-1]

        flat_boxes = boxes.reshape(-1, 4)
        batch_inds = torch.arange(B, device=self.device).repeat_interleave(boxes.shape[1]).float().unsqueeze(1)

        scale = torch.tensor([W_map, H_map, W_map, H_map], device=self.device)
        scaled_boxes = flat_boxes * scale

        rois = torch.cat([batch_inds, scaled_boxes], dim=1)

        pooled_feats = ops.roi_align(feature_map.float(), rois, output_size=(1, 1), spatial_scale=1.0, aligned=True)
        roi_features = pooled_feats.view(B, boxes.shape[1], -1)

        return roi_features


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> Testing FrozenClipImageEmbedder_RoI (Standard Pattern)...")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    local_path = "/path/to/clip/clip-vit-large-patch14/"

    if os.path.exists(local_path):
        try:
            embedder = FrozenClipImageEmbedder_RoI(version=local_path, device=device)
            print(f"Loaded successfully.")
            print(f"Target Resolution: {embedder.target_resolution}")
            print(f"Mean: {embedder.mean.flatten()}")

            img = torch.randn(2, 3, 512, 512).to(device)
            box = torch.rand(2, 5, 4).to(device)
            out = embedder(img, box)

            print(f"Output shape: {out.shape}")
            assert out.shape == (2, 5, 1024)
            print("Test Passed!")

        except Exception as e:
            import traceback

            traceback.print_exc()
    else:
        print("Path not found.")
    print("=" * 50)