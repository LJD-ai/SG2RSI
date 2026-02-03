import os
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from src.datasets.rs_dataset import HybridSceneGraphDataset
from src.datasets.dataset import MyDataset
import numpy as np
import json

class AeroGenSceneGraphDataset(Dataset):
    def __init__(self, aero_ann_path: str,
                 aero_img_path: str,
                 json_file_path:str,
                 resolution: int,
                 mask_size: int,
                 mode: str,sg_root: str,visual_feature_dir:str,
                 sg_split: str,
                 bg_vocab_path: str = "/path/to/bg_node_vocab.json",
                 bg_embeddings_path: str = "/path/to/bg_node_embeddings.pt",
                 bg_mapping_path: str = "/path/to/image_background_mapping.json",
                 max_sg_nodes: int = 50, max_sg_edges: int = 2500,**kwargs):
        """
        Integrates AeroGen image dataset with pre-encoded scene graph dataset.

        Args:
            aero_dataset (MyDataset): Instantiated AeroGen dataset object.
            sg_dataset (HybridSceneGraphDataset): Instantiated scene graph dataset object.
            max_sg_nodes (int): Maximum number of nodes for scene graph padding, crucial for batching.
        """
        super().__init__()
        print("Instantiating the combined AeroGenSceneGraphDataset with flat parameters...")

        print("--> Loading Background Resources...")
        # Load image to background category mapping {img_name: [label_str]}
        with open(bg_mapping_path, 'r') as f:
            self.bg_mapping = json.load(f)

        # Load background vocabulary {label_str: id}
        with open(bg_vocab_path, 'r') as f:
            self.bg_vocab = json.load(f)

        # Load pre-computed CLIP text embeddings [Num_Classes, 768]
        self.bg_embeddings = torch.load(bg_embeddings_path, map_location='cpu')

        # Define full image box (rotated box format: x1,y1, x2,y1, x2,y2, x1,y2)
        res = 64
        self.bg_box_np =  np.array(
            [0.0, 0.0,   # Top-Left
             res, 0.0,   # Top-Right
             res, res,   # Bottom-Right
             0.0, res],  # Bottom-Left
            dtype=np.float32
        )
        print("Background resources loaded.")


        print("--> Instantiating internal MyDataset...")
        self.aero_dataset = MyDataset(
            original_path=aero_ann_path,
            image_file_path=aero_img_path,
            json_file_path = json_file_path,
            resolution=resolution,
            mask_size=mask_size,
            mode=mode
        )

        print("--> Instantiating internal HybridSceneGraphDataset...")
        self.sg_dataset = HybridSceneGraphDataset(
            root=sg_root,
            visual_feature_dir=visual_feature_dir,
            split=sg_split
        )
        self.max_sg_nodes = max_sg_nodes
        self.max_sg_edges = max_sg_edges

        if len(self.sg_dataset) > 0:
            sample_sg = self.sg_dataset[0]
            self.node_dim = sample_sg.x.shape[1]
            self.geom_dim = sample_sg.geom_attr.shape[1]
            self.edge_dim = sample_sg.edge_attr.shape[1]
            self.c_global_dim = sample_sg.c_global.shape[-1]
        else:
            # If scene graph dataset is empty, set defaults or raise error
            raise ValueError("Scene graph dataset cannot be empty!")

        print("Building a map from image filename to scene graph index for fast lookups...")
        self.sg_map = {os.path.splitext(sg.image_id)[0]: i
                       for i, sg in enumerate(tqdm(self.sg_dataset, desc="Mapping scene graphs"))}
        print("Map built successfully. Combined dataset is ready.")

    def __len__(self):
        # Length of combined dataset is determined by primary dataset (AeroGen)
        return len(self.aero_dataset)

    def _inject_background_node(self, batch, filename_stem):
        """Add background node to batch's bboxes, category_conditions and mask_vector."""
        bg_labels = self.bg_mapping.get(filename_stem, [])
        if bg_labels:
            bg_label = bg_labels[0]
            bg_id = self.bg_vocab.get(bg_label, 0)
        else:
            bg_id = 0

        bg_embed = self.bg_embeddings[bg_id].numpy()

        orig_bboxes = batch['bboxes']
        new_bboxes = np.vstack([orig_bboxes, self.bg_box_np[np.newaxis, :]])

        orig_cond = batch['category_conditions']
        new_cond = np.vstack([orig_cond, bg_embed])

        orig_mask = batch['mask_vector']
        new_mask = np.concatenate([orig_mask, np.array([1.0], dtype=orig_mask.dtype)])

        batch['bboxes'] = new_bboxes
        batch['category_conditions'] = new_cond
        batch['mask_vector'] = new_mask

        return batch

    def __getitem__(self, index):
        final_batch = self.aero_dataset[index]
        filename = final_batch['filename']
        base_filename, _ = os.path.splitext(filename)

        final_batch = self._inject_background_node(final_batch, base_filename)

        sg_index = self.sg_map.get(base_filename)

        if sg_index is not None:
            sg_data = self.sg_dataset[sg_index]
            raw_bboxes_list = final_batch["raw_bboxes"]

            my_bboxes_canonical = []
            for x_coords, y_coords in raw_bboxes_list:
                interleaved = [val for pair in zip(x_coords, y_coords) for val in pair]
                my_bboxes_canonical.append(interleaved)
            my_bboxes_np = np.array(my_bboxes_canonical)

            sg_geom_np = sg_data.geom_attr.numpy()
            new_order_indices = []
            available_sg_indices = set(range(sg_geom_np.shape[0]))
            for my_bbox in my_bboxes_np:
                matches = np.where(np.all(np.isclose(sg_geom_np, my_bbox), axis=1))[0]
                if len(matches) > 0:
                    match_index = matches[0]
                    new_order_indices.append(match_index)
                    if match_index in available_sg_indices:
                        available_sg_indices.remove(match_index)
            remaining_indices = sorted(list(available_sg_indices))
            new_order_indices.extend(remaining_indices)
            reorder_map = torch.tensor(new_order_indices, dtype=torch.long)

            node_feat = sg_data.x[reorder_map]
            node_feat_desc = sg_data.x_desc[reorder_map]
            geom_feat = sg_data.geom_attr[reorder_map]
            node_type = sg_data.node_type[reorder_map]

            old_to_new_idx_map = torch.zeros(sg_data.num_nodes, dtype=torch.long)
            old_to_new_idx_map[reorder_map] = torch.arange(reorder_map.size(0))
            edge_index = old_to_new_idx_map[sg_data.edge_index]
            edge_attr = sg_data.edge_attr

            c_global = sg_data.c_global
            c_global_desc = sg_data.c_global_desc
            if c_global.dim() == 2 and c_global.shape[0] == 1:
                c_global = c_global.squeeze(0)
            if c_global_desc.dim() == 2 and c_global_desc.shape[0] == 1:
                c_global_desc = c_global_desc.squeeze(0)

            K_nodes = self.max_sg_nodes
            K_edges = self.max_sg_edges

            if node_feat.shape[0] > K_nodes:
                keep_indices = torch.arange(K_nodes, device=node_feat.device)
                bg_indices = torch.nonzero(node_type == 2).view(-1)

                overflow_bg = bg_indices[bg_indices >= K_nodes]

                if len(overflow_bg) > 0:
                    bg_to_save = overflow_bg[0]
                    keep_indices[-1] = bg_to_save

                node_feat = node_feat[keep_indices]
                node_feat_desc = node_feat_desc[keep_indices]
                geom_feat = geom_feat[keep_indices]
                node_type = node_type[keep_indices]

                # Reconstruct edges after node truncation
                old_num_nodes = edge_index.max().item() + 1
                map_size = max(old_num_nodes, int(keep_indices.max().item()) + 1)

                id_mapper = torch.full((map_size,), -1, dtype=torch.long, device=edge_index.device)
                id_mapper[keep_indices] = torch.arange(len(keep_indices), device=edge_index.device)

                new_src = id_mapper[edge_index[0]]
                new_dst = id_mapper[edge_index[1]]

                edge_mask = (new_src >= 0) & (new_dst >= 0)

                edge_index = torch.stack([new_src[edge_mask], new_dst[edge_mask]], dim=0)
                edge_attr = edge_attr[edge_mask]

            if edge_index.shape[1] > K_edges:
                edge_index = edge_index[:, :K_edges]
                edge_attr = edge_attr[:K_edges]

            num_nodes = node_feat.shape[0]
            num_edges = edge_index.shape[1]

            padded_nodes = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)
            padded_nodes_desc = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)

            padded_geom = torch.zeros((self.max_sg_nodes, self.geom_dim), dtype=torch.float)
            if num_nodes > 0:
                padded_nodes[:num_nodes, :] = node_feat
                padded_nodes_desc[:num_nodes, :] = node_feat_desc
                padded_geom[:num_nodes, :] = geom_feat

            padded_edge_index = torch.zeros((2, self.max_sg_edges), dtype=torch.long)
            padded_edge_attr = torch.zeros((self.max_sg_edges, self.edge_dim), dtype=torch.float)
            padded_node_type = torch.zeros(self.max_sg_nodes, dtype=torch.long)
            if num_edges > 0:
                padded_edge_index[:, :num_edges] = edge_index
                padded_edge_attr[:num_edges, :] = edge_attr
                padded_node_type[:num_nodes] = node_type

            node_mask = torch.zeros(self.max_sg_nodes, dtype=torch.float)
            node_mask[:num_nodes] = 1.0
            edge_mask = torch.zeros(self.max_sg_edges, dtype=torch.float)
            edge_mask[:num_edges] = 1.0

            final_batch['scene_graph_nodes'] = padded_nodes
            final_batch['scene_graph_nodes_desc'] = padded_nodes_desc
            final_batch['scene_graph_geom_attr'] = padded_geom
            final_batch['scene_graph_edge_index'] = padded_edge_index
            final_batch['scene_graph_edge_attr'] = padded_edge_attr
            final_batch['scene_graph_node_mask'] = node_mask
            final_batch['scene_graph_edge_mask'] = edge_mask
            final_batch['scene_graph_node_type'] = padded_node_type
            final_batch['scene_graph_c_global'] = c_global
            final_batch['scene_graph_c_global_desc'] = c_global_desc
        else:
            final_batch['scene_graph_nodes'] = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)
            final_batch['scene_graph_nodes_desc'] = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)
            final_batch['scene_graph_geom_attr'] = torch.zeros((self.max_sg_nodes, self.geom_dim), dtype=torch.float)
            final_batch['scene_graph_edge_index'] = torch.zeros((2, self.max_sg_edges), dtype=torch.long)
            final_batch['scene_graph_edge_attr'] = torch.zeros((self.max_sg_edges, self.edge_dim), dtype=torch.float)
            final_batch['scene_graph_node_mask'] = torch.zeros(self.max_sg_nodes, dtype=torch.float)
            final_batch['scene_graph_edge_mask'] = torch.zeros(self.max_sg_edges, dtype=torch.float)
            final_batch['scene_graph_node_type'] = torch.zeros(self.max_sg_nodes, dtype=torch.long)
            final_batch['scene_graph_c_global'] = torch.zeros(self.c_global_dim, dtype=torch.float)
            final_batch['scene_graph_c_global_desc'] = torch.zeros(self.c_global_dim, dtype=torch.float)

        if 'raw_bboxes' in final_batch:
            final_batch.pop('raw_bboxes')

        return final_batch


if __name__ == '__main__':
    AERO_ANNOTATIONS_PATH = '/path/to/Annotations/Oriented_Bounding_Boxes/'
    AERO_IMAGES_PATH = '/path/to/JPEGImages/'
    SCENE_GRAPH_ROOT_PATH = '/path/to/RemoteScence'
    visual_feature_dir = "/path/to/visual_features"
    MAX_NODES = 50
    MAX_EDGES = 2500
    combined_dataset = AeroGenSceneGraphDataset(
        aero_ann_path=AERO_ANNOTATIONS_PATH,
        aero_img_path=AERO_IMAGES_PATH,
        resolution=512,
        mask_size=64,
        mode='train',
        sg_root=SCENE_GRAPH_ROOT_PATH,
        visual_feature_dir=visual_feature_dir,
        sg_split='train',
        max_sg_nodes=MAX_NODES,
        max_sg_edges=MAX_EDGES
    )

    print(f"\nTotal length of the combined dataset: {len(combined_dataset)}")

    if len(combined_dataset) > 0:
        indices_to_test = [0, 1, 5, 42, 100, 1234]

        for index in indices_to_test:
            if index >= len(combined_dataset):
                print(
                    f"\n Warning: Index {index} is out of bounds (dataset size is {len(combined_dataset)}). Skipping.")
                continue

            print(f"\n--- Fetching sample for index: {index} ---")
            try:
                sample = combined_dataset[index]

                print("\nKeys in the sample batch:")
                print(sorted(sample.keys()))

                print("\nShapes of the data in the sample:")
                for key, value in sample.items():
                    if isinstance(value, torch.Tensor):
                        print(f"- {key}: {value.dtype}, {value.shape}")
                    elif isinstance(value, np.ndarray):
                        print(f"- {key}: {value.dtype}, {value.shape}")
                    else:
                        print(f"- {key}: {type(value)}, value: '{value}'")

                assert 'scene_graph_nodes' in sample
                assert sample['scene_graph_nodes'].shape[0] == MAX_NODES

                print(f"\n Validation for index {index} successful!")

            except Exception as e:
                print(f"  ERROR fetching or validating index {index}: {e}")
                import traceback

                traceback.print_exc()

    else:
        print("\nCombined dataset is empty. Cannot perform validation.")

    print("\n" + "=" * 20)
    print("Performing Comprehensive Verification on all samples...")
    print("=" * 20)

    mismatch_count = 0
    aero_files_without_sg = 0

    internal_aero_dataset = combined_dataset.aero_dataset
    internal_sg_dataset = combined_dataset.sg_dataset

    for i in tqdm(range(len(internal_aero_dataset)), desc="Verifying alignment"):
        aero_filename = internal_aero_dataset[i]['filename']

        base_filename, _ = os.path.splitext(aero_filename)

        sg_index = combined_dataset.sg_map.get(base_filename)

        if sg_index is not None:
            sg_image_id = internal_sg_dataset[sg_index].image_id
            sg_base_filename, _ = os.path.splitext(sg_image_id)

            if base_filename != sg_base_filename:
                print(f"  MISMATCH FOUND at AeroGen index {i}:")
                print(f"     AeroGen filename: {aero_filename}")
                print(f"     Mapped to SG index {sg_index} with image_id: {sg_image_id}")
                mismatch_count += 1
        else:
            aero_files_without_sg += 1

    print("\n--- Verification Report ---")
    if mismatch_count == 0:
        print(" Success! Found 0 mismatches. All available scene graphs are correctly aligned.")
    else:
        print(f" Warning! Found {mismatch_count} mismatches.")

    print(
        f" Info: Found {aero_files_without_sg} files in the primary AeroGen dataset that do not have a corresponding scene graph.")
    print(f"Total files checked: {len(internal_aero_dataset)}.")
