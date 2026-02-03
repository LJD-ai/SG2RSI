import os
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from src.datasets.rs_dataset import HybridSceneGraphDataset
from src.datasets.dataset import MyDataset
import numpy as np


class AeroGenSceneGraphDataset(Dataset):
    def __init__(self, aero_ann_path: str,
                 aero_img_path: str,
                 resolution: int,
                 mask_size: int,
                 mode: str, sg_root: str, visual_feature_dir: str,
                 sg_split: str, max_sg_nodes: int = 50, max_sg_edges: int = 2500, **kwargs):
        """
        Integrates AeroGen image dataset with pre-encoded scene graph dataset.

        Args:
            aero_dataset (MyDataset): Instantiated AeroGen dataset object.
            sg_dataset (HybridSceneGraphDataset): Instantiated scene graph dataset object.
            max_sg_nodes (int): Maximum number of nodes for scene graph padding, crucial for batching.
        """
        super().__init__()
        print("Instantiating the combined AeroGenSceneGraphDataset with flat parameters...")
        print("--> Instantiating internal MyDataset...")
        self.aero_dataset = MyDataset(
            original_path=aero_ann_path,
            image_file_path=aero_img_path,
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

        print("Initializing combined dataset...")
        print("Building a map from image filename to scene graph index for fast lookups...")
        # Core mapping logic remains unchanged, it's very correct
        self.sg_map = {os.path.splitext(sg.image_id)[0]: i
                       for i, sg in enumerate(tqdm(self.sg_dataset, desc="Mapping scene graphs"))}
        print("Map built successfully. The combined dataset is ready.")

    def __len__(self):
        # Length of combined dataset is determined by primary dataset (AeroGen)
        return len(self.aero_dataset)

    def __getitem__(self, index):
        # 1. Get standard batch data from primary dataset (images, bounding boxes, etc.)
        final_batch = self.aero_dataset[index]
        filename = final_batch['filename']
        base_filename, _ = os.path.splitext(filename)
        sg_index = self.sg_map.get(base_filename)

        # 4. If matching scene graph is found, process and add to batch
        if sg_index is not None:
            # a. Get original Data object from scene graph dataset
            sg_data = self.sg_dataset[sg_index]
            raw_bboxes_list = final_batch["raw_bboxes"]

            my_bboxes_canonical = []
            for x_coords, y_coords in raw_bboxes_list:
                # Use zip to interleave x and y pairs, then flatten
                interleaved = [val for pair in zip(x_coords, y_coords) for val in pair]
                my_bboxes_canonical.append(interleaved)
            my_bboxes_np = np.array(my_bboxes_canonical)

            sg_geom_np = sg_data.geom_attr.numpy()
            new_order_indices = []
            available_sg_indices = set(range(sg_geom_np.shape[0]))
            for my_bbox in my_bboxes_np:
                # Use np.isclose for float-safe comparison
                matches = np.where(np.all(np.isclose(sg_geom_np, my_bbox), axis=1))[0]
                if len(matches) > 0:
                    match_index = matches[0]
                    new_order_indices.append(match_index)
                    if match_index in available_sg_indices:
                        available_sg_indices.remove(match_index)
            remaining_indices = sorted(list(available_sg_indices))
            new_order_indices.extend(remaining_indices)
            reorder_map = torch.tensor(new_order_indices, dtype=torch.long)

            # b. Extract node features and edge index
            node_feat = sg_data.x[reorder_map]
            node_feat_desc = sg_data.x_desc[reorder_map]
            geom_feat = sg_data.geom_attr[reorder_map]
            node_type = sg_data.node_type[reorder_map]

            old_to_new_idx_map = torch.zeros(sg_data.num_nodes, dtype=torch.long)
            old_to_new_idx_map[reorder_map] = torch.arange(reorder_map.size(0))
            edge_index = old_to_new_idx_map[sg_data.edge_index]
            edge_attr = sg_data.edge_attr

            c_global = sg_data.c_global  # Extract c_global
            c_global_desc = sg_data.c_global_desc
            if c_global.dim() == 2 and c_global.shape[0] == 1:
                c_global = c_global.squeeze(0)
            if c_global_desc.dim() == 2 and c_global_desc.shape[0] == 1:
                c_global_desc = c_global_desc.squeeze(0)

            K_nodes = self.max_sg_nodes
            K_edges = self.max_sg_edges

            if node_feat.shape[0] > K_nodes:
                # 1. Check if background node (Type 2) will be cut off due to being beyond K_nodes
                # Get all background node indices
                keep_indices = torch.arange(K_nodes, device=node_feat.device)
                bg_indices = torch.nonzero(node_type == 2).view(-1)

                # Check if there are background nodes with index >= K_nodes
                overflow_bg = bg_indices[bg_indices >= K_nodes]

                if len(overflow_bg) > 0:
                    # Strategy: If background is pushed out, force the last safe position [K-1] for background
                    # We only save one background (typically just one), take the first overflow
                    bg_to_save = overflow_bg[0]  # Take first overflow background
                    keep_indices[-1] = bg_to_save

                node_feat = node_feat[keep_indices]
                node_feat_desc = node_feat_desc[keep_indices]
                geom_feat = geom_feat[keep_indices]
                node_type = node_type[keep_indices]

                # Step 3: Reconstruct Edges - This is the core!
                # a. Build mapping table: old_index -> new_index
                # Initialize all to -1 (indicates node was deleted)
                old_num_nodes = edge_index.max().item() + 1  # Get original graph's max node count
                # For safety, mapping table size takes max(original node count, node_feat original rows)
                map_size = max(old_num_nodes, int(keep_indices.max().item()) + 1)

                id_mapper = torch.full((map_size,), -1, dtype=torch.long, device=edge_index.device)

                # Set mapping rule: keep_indices[i] (old ID) maps to i (new ID)
                id_mapper[keep_indices] = torch.arange(len(keep_indices), device=edge_index.device)

                # b. Translate edge_index
                # Edges connecting to "deleted nodes" will translate to -1
                new_src = id_mapper[edge_index[0]]
                new_dst = id_mapper[edge_index[1]]

                # c. Generate mask: only keep edges with both ends valid
                edge_mask = (new_src >= 0) & (new_dst >= 0)

                # d. Apply mask and reorganize
                edge_index = torch.stack([new_src[edge_mask], new_dst[edge_mask]], dim=0)
                edge_attr = edge_attr[edge_mask]

            if edge_index.shape[1] > K_edges:
                edge_index = edge_index[:, :K_edges]
                edge_attr = edge_attr[:K_edges]

            # Update final count for subsequent Padding use
            num_nodes = node_feat.shape[0]
            num_edges = edge_index.shape[1]

            # Pad all variable-length tensors

            # a. Pad node-related features (node_feat, geom_feat)
            padded_nodes = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)
            padded_nodes_desc = torch.zeros((self.max_sg_nodes, self.node_dim), dtype=torch.float)

            padded_geom = torch.zeros((self.max_sg_nodes, self.geom_dim), dtype=torch.float)
            if num_nodes > 0:
                padded_nodes[:num_nodes, :] = node_feat
                padded_nodes_desc[:num_nodes, :] = node_feat_desc
                padded_geom[:num_nodes, :] = geom_feat

            # b. Pad edge-related features (edge_index, edge_attr)
            padded_edge_index = torch.zeros((2, self.max_sg_edges), dtype=torch.long)
            padded_edge_attr = torch.zeros((self.max_sg_edges, self.edge_dim), dtype=torch.float)
            padded_node_type = torch.zeros(self.max_sg_nodes, dtype=torch.long)
            if num_edges > 0:
                padded_edge_index[:, :num_edges] = edge_index
                padded_edge_attr[:num_edges, :] = edge_attr
                padded_node_type[:num_nodes] = node_type

            # c. Create corresponding masks (node_mask, edge_mask)
            node_mask = torch.zeros(self.max_sg_nodes, dtype=torch.float)
            node_mask[:num_nodes] = 1.0
            edge_mask = torch.zeros(self.max_sg_edges, dtype=torch.float)
            edge_mask[:num_edges] = 1.0

            # Add all padded tensors to batch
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
            # 3. If no match found, provide all required zero tensor placeholders
            # Use dimensions safely obtained in __init__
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
    # Configure paths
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
        print("\nFetching the first sample from the combined dataset...")
        first_sample = combined_dataset[0]

        print("\nKeys in the first sample batch:")
        print(sorted(first_sample.keys()))

        print("\nShapes of the data in the first sample:")
        for key, value in first_sample.items():
            if isinstance(value, torch.Tensor):
                print(f"- {key}: {value.dtype}, {value.shape}")
            elif isinstance(value, np.ndarray):
                print(f"- {key}: {value.dtype}, {value.shape}")
            else:
                print(f"- {key}: {type(value)}, value: '{value}'")

        assert 'scene_graph_nodes' in first_sample
        assert 'scene_graph_geom_attr' in first_sample
        assert 'scene_graph_edge_index' in first_sample
        assert 'scene_graph_edge_attr' in first_sample
        assert 'scene_graph_node_mask' in first_sample
        assert 'scene_graph_edge_mask' in first_sample

        assert first_sample['scene_graph_nodes'].shape[0] == MAX_NODES
        assert first_sample['scene_graph_geom_attr'].shape[0] == MAX_NODES
        assert first_sample['scene_graph_edge_index'].shape == (2, MAX_EDGES)
        assert first_sample['scene_graph_edge_attr'].shape[0] == MAX_EDGES
        assert first_sample['scene_graph_node_mask'].shape[0] == MAX_NODES
        assert first_sample['scene_graph_edge_mask'].shape[0] == MAX_EDGES

        assert first_sample['scene_graph_node_type'].shape == (MAX_NODES,)
        assert first_sample['scene_graph_node_type'].dtype == torch.long
        assert first_sample['scene_graph_c_global'].shape == (combined_dataset.c_global_dim,)
        assert first_sample['scene_graph_c_global'].dtype == torch.float

        print("\nValidation successful! The combined dataset is correctly structured.")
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