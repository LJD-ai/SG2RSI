# support VOC2007 xml file
import sys

if './' not in sys.path:
    sys.path.append('./')
import os
import torch
import numpy as np
from PIL import Image
import einops
from tqdm import tqdm
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from src.datasets.new_dataset_test import AeroGenSceneGraphDataset

# Single GPU environment setup
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Single GPU] Running on device: {device}")

def create_model(config_path):
    config = OmegaConf.load(config_path)
    model = instantiate_from_config(config.model).cpu()
    print(f'Loaded model config from [{config_path}]')
    return model

print("Loading model...")
model = create_model('configs/stable-diffusion/dual/v1-finetune-DIOR-R.yaml')
print(model)
model.load_state_dict(load_state_dict(ckpt_file_path, location='cpu'), strict=False)

# Define paths and parameters
original_path = '/path/to/DIOR-VOC/Annotations/Oriented_Bounding_Boxes'
image_file_path = '/path/to/JPEGImages/'
SCENE_GRAPH_ROOT_PATH = "/path/to/RemoteScence"
ckpt_file_path = '/path/to/last.ckpt'
output_dir = '/path/to/output'
visual_feature_dir = '/path/to/visual_features'

resolution = 512
mask_size = 64
num_samples = 1
ddim_steps = 50
H = 512
W = 512
batch_size = 1

# Create dataset
MAX_NODES = 50
MAX_EDGES = 2500
print("Initializing Dataset...")
dataset = AeroGenSceneGraphDataset(
    aero_ann_path=original_path,
    aero_img_path=image_file_path,
    resolution=512,
    mask_size=64,
    mode='test',
    sg_root=SCENE_GRAPH_ROOT_PATH,
    visual_feature_dir=visual_feature_dir,
    sg_split='test',
    max_sg_nodes=MAX_NODES,
    max_sg_edges=MAX_EDGES
)
print(f"Dataset loaded. Total samples: {len(dataset)}")

# Helper functions
def get_state_dict(d):
    return d.get('state_dict', d)

def load_state_dict(ckpt_path, location='cpu'):
    _, extension = os.path.splitext(ckpt_path)
    if extension.lower() == ".safetensors":
        import safetensors.torch
        state_dict = safetensors.torch.load_file(ckpt_path, device=location)
    else:
        state_dict = get_state_dict(torch.load(ckpt_path, map_location=torch.device(location)))
    state_dict = get_state_dict(state_dict)
    print(f'Loaded state_dict from [{ckpt_path}]')
    return state_dict



# Move model to GPU
model = model.to(device)
model.eval()

ddim_sampler = DDIMSampler(model)

def repeat_tensor(tensor, num_repeats):
    expanded_tensor = tensor.unsqueeze(1).repeat(1, num_repeats, *[1 for _ in range(tensor.dim() - 1)])
    return expanded_tensor.view(-1, *tensor.shape[1:])

all_indices = list(range(len(dataset)))

print(f"Processing all {len(all_indices)} images on single GPU.")

iterator = tqdm(range(0, len(all_indices), batch_size), desc="Inferencing")
num = 0

for i in iterator:
    batch_indices = all_indices[i: min(i + batch_size, len(all_indices))]

    if len(batch_indices) == 0:
        break

    batch_infodicts = [dataset[idx] for idx in batch_indices]
    batch_filenames = [infodict['filename'] for infodict in batch_infodicts]
    batch_prompts = [infodict['txt'] for infodict in batch_infodicts]

    files_to_skip = []
    for idx, filename in enumerate(batch_filenames):
        save_path = os.path.join(output_dir, filename.replace('.xml', '.jpg'))
        if os.path.exists(save_path):
            files_to_skip.append(idx)
            # print(f'Skipping {save_path}, already exists.')

    if len(files_to_skip) == len(batch_filenames):
        continue

    valid_indices = [idx for idx in range(len(batch_infodicts)) if idx not in files_to_skip]
    valid_batch_infodicts = [batch_infodicts[idx] for idx in valid_indices]
    valid_batch_prompts = [batch_prompts[idx] for idx in valid_indices]

    if len(valid_batch_infodicts) == 0:
        continue

    with torch.no_grad():
        batch_mask_control = torch.stack(
            [torch.from_numpy(infodict['mask_conditions']).float() for infodict in valid_batch_infodicts], dim=0
        ).to(device)
        batch_category_control = torch.stack(
            [torch.from_numpy(infodict['category_conditions']).float() for infodict in valid_batch_infodicts], dim=0
        ).to(device)
        batch_bbox_control = torch.stack(
            [torch.from_numpy(infodict['bboxes']).float() for infodict in valid_batch_infodicts], dim=0
        ).to(device)
        batch_mask_vector = torch.stack(
            [torch.from_numpy(infodict['mask_vector']).float() for infodict in valid_batch_infodicts], dim=0
        ).to(device)

        batch_sg_nodes = torch.stack([infodict['scene_graph_nodes'] for infodict in valid_batch_infodicts]).to(device)
        batch_sg_nodes_desc = torch.stack(
            [infodict['scene_graph_nodes_desc'] for infodict in valid_batch_infodicts]).to(device)
        batch_sg_geom_attr = torch.stack([infodict['scene_graph_geom_attr'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_edge_index = torch.stack(
            [infodict['scene_graph_edge_index'] for infodict in valid_batch_infodicts]).to(device)
        batch_sg_edge_attr = torch.stack([infodict['scene_graph_edge_attr'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_node_mask = torch.stack([infodict['scene_graph_node_mask'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_edge_mask = torch.stack([infodict['scene_graph_edge_mask'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_node_type = torch.stack([infodict['scene_graph_node_type'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_c_global = torch.stack([infodict['scene_graph_c_global'] for infodict in valid_batch_infodicts]).to(
            device)
        batch_sg_c_global_desc = torch.stack(
            [infodict['scene_graph_c_global_desc'] for infodict in valid_batch_infodicts]).to(device)

        # Repeat each item `num_samples` times
        total_samples = len(valid_batch_infodicts) * num_samples
        batch_prompts_repeated = []
        for prompt in valid_batch_prompts:
            batch_prompts_repeated.extend([prompt] * num_samples)

        # Expand and repeat tensors
        batch_mask_control_repeated = repeat_tensor(batch_mask_control, num_samples)
        batch_category_control_repeated = repeat_tensor(batch_category_control, num_samples)
        batch_bbox_control_repeated = repeat_tensor(batch_bbox_control, num_samples)
        batch_mask_vector_repeated = repeat_tensor(batch_mask_vector, num_samples)

        batch_sg_nodes_repeated = repeat_tensor(batch_sg_nodes, num_samples)
        batch_sg_nodes_desc_repeated = repeat_tensor(batch_sg_nodes_desc, num_samples)
        batch_sg_geom_attr_repeated = repeat_tensor(batch_sg_geom_attr, num_samples)
        batch_sg_edge_index_repeated = repeat_tensor(batch_sg_edge_index, num_samples)
        batch_sg_edge_attr_repeated = repeat_tensor(batch_sg_edge_attr, num_samples)
        batch_sg_node_mask_repeated = repeat_tensor(batch_sg_node_mask, num_samples)
        batch_sg_edge_mask_repeated = repeat_tensor(batch_sg_edge_mask, num_samples)
        batch_sg_node_type_repeated = repeat_tensor(batch_sg_node_type, num_samples)
        batch_sg_c_global_repeated = repeat_tensor(batch_sg_c_global, num_samples)
        batch_sg_c_global_desc_repeated = repeat_tensor(batch_sg_c_global_desc, num_samples)

        # Get conditioning
        c_crossattn = model.get_learned_conditioning(batch_prompts_repeated)
        un_c_crossattn = model.get_learned_conditioning([""] * total_samples)

        # Prepare conditioning dictionaries
        cond = {
            "c_crossattn": [c_crossattn],
            "bbox_control": [batch_bbox_control_repeated],
            "category_control": [batch_category_control_repeated],
            "mask_control": [batch_mask_control_repeated],
            "mask_vector": [batch_mask_vector_repeated],
            "sg_nodes": batch_sg_nodes_repeated,
            "sg_nodes_desc": batch_sg_nodes_desc_repeated,
            "sg_geom_attr": batch_sg_geom_attr_repeated,
            "sg_edge_index": batch_sg_edge_index_repeated,
            "sg_edge_attr": batch_sg_edge_attr_repeated,
            "sg_node_mask": batch_sg_node_mask_repeated,
            "sg_edge_mask": batch_sg_edge_mask_repeated,
            "sg_node_type": batch_sg_node_type_repeated,
            "sg_c_global": batch_sg_c_global_repeated,
            "sg_c_global_desc": batch_sg_c_global_desc_repeated
        }
        un_cond = {
            "c_crossattn": [un_c_crossattn],
            "bbox_control": [batch_bbox_control_repeated],
            "category_control": [batch_category_control_repeated],
            "mask_control": [batch_mask_control_repeated],
            "mask_vector": [batch_mask_vector_repeated],
            "sg_nodes": batch_sg_nodes_repeated,
            "sg_nodes_desc": batch_sg_nodes_desc_repeated,
            "sg_geom_attr": batch_sg_geom_attr_repeated,
            "sg_edge_index": batch_sg_edge_index_repeated,
            "sg_edge_attr": batch_sg_edge_attr_repeated,
            "sg_node_mask": batch_sg_node_mask_repeated,
            "sg_edge_mask": batch_sg_edge_mask_repeated,
            "sg_node_type": batch_sg_node_type_repeated,
            "sg_c_global": batch_sg_c_global_repeated,
            "sg_c_global_desc": batch_sg_c_global_desc_repeated
        }
        shape = (4, H // 8, W // 8)
        samples, _ = ddim_sampler.sample(
            ddim_steps, total_samples, shape, cond, verbose=False, eta=0.2,
            unconditional_guidance_scale=9.0,
            unconditional_conditioning=un_cond
        )

    # Decode and save samples
    x_samples = model.decode_first_stage(samples)
    x_samples = (einops.rearrange(x_samples, 'b c h w -> b h w c') * 127.5 + 127.5
                 ).cpu().numpy().clip(0, 255).astype(np.uint8)

    valid_batch_filenames = [info['filename'] for info in valid_batch_infodicts]

    for idx, image_data in enumerate(x_samples):
        img_index = idx // num_samples
        filename = valid_batch_filenames[img_index]
        save_path = os.path.join(output_dir, filename.replace('.xml', '.jpg'))

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        image = Image.fromarray(image_data)
        image.save(save_path)

    num += len(valid_batch_infodicts)

print("Inference finished.")