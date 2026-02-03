import torch
import json
import os
import os.path as osp
import re
from glob import glob
from tqdm import tqdm

from torch_geometric.data import InMemoryDataset, Data


class HybridSceneGraphDataset(InMemoryDataset):
    """
    Dataset for loading custom JSON scene graphs with vocabulary and embeddings.

    Stores integer indices for nodes and edges rather than full embedding vectors
    for memory efficiency.
    """

    def __init__(self, root, visual_feature_dir, split='train', transform=None, pre_transform=None, pre_filter=None):
        self.visual_feature_dir = visual_feature_dir
        assert split in ['train', 'val', 'test']
        self.split = split.lower()
        super().__init__(root, transform, pre_transform, pre_filter)

        path = osp.join(self.processed_dir, f'{self.split}.pt')
        self.data, self.slices = torch.load(path)

        try:
            with open(osp.join(self.processed_dir, 'fg_category_map.json'), 'r') as f:
                fg_node_artifacts = json.load(f)
            with open(osp.join(self.processed_dir, 'bg_category_map.json'), 'r') as f:
                bg_node_artifacts = json.load(f)
            with open(osp.join(self.processed_dir, 'base_label_map.json'), 'r') as f:
                global_artifacts = json.load(f)
        except FileNotFoundError:
            print("Initialization warning: Category mapping files not yet generated. They will be available after process() runs.")
            return

        self.fg_node_class_names = fg_node_artifacts['names']
        self.bg_node_class_names = bg_node_artifacts['names']
        self.global_class_names = global_artifacts['names']

        self.num_fg_node_classes = len(self.fg_node_class_names)
        self.num_bg_node_classes = len(self.bg_node_class_names)
        self.num_global_classes = len(self.global_class_names)


    def _normalize_label(self, label: str) -> str:
        """Normalize label for vocabulary matching."""
        label = label.replace('-', ' ')
        label = re.sub(r'(?<!^)(?=[A-Z])', ' ', label)
        return label.lower().strip()

    @property
    def raw_dir(self):
        return osp.join(self.root, 'raw')

    @property
    def processed_dir(self):
        return osp.join(self.root, 'processed')

    @property
    def raw_file_names(self):
        return [
            'jsons',
            'fg_node_vocab.json', 'fg_node_embeddings.pt',
            'bg_node_vocab.json', 'bg_node_embeddings.pt',
            'global_vocab.json',  'global_embeddings.pt',
            'relation_vocab.json','relation_embeddings.pt'
        ]

    @property
    def processed_file_names(self):
        return ['train.pt', 'val.pt', 'test.pt']

    def download(self):
        expected_structure_message = (
            f"\n[!] Preprocessed data not found!\n"
            f"Please run 'build_hybrid_artifacts_v2.py' script first and organize its output\n"
            f"into the 'raw' folder under your specified 'root' directory.\n"
            f"The final structure should look like:\n\n"
            f"{self.root}/\n"
            f"└── raw/\n"
            f"    ├── jsons/\n"
            f"    │   ├── train/\n"
            f"    │   │   └── ...\n"
            f"    │   ├── val/\n"
            f"    │   └── test/\n"
            f"    ├── fg_node_vocab.json\n"
            f"    ├── relation_vocab.json\n"
            f"    ├── fg_node_embeddings.pt\n"
            f"    └── relation_embeddings.pt\n"
        )
        print(expected_structure_message)

        for split in ['train', 'val', 'test']:
            required_dir = osp.join(self.raw_dir, 'jsons', split)
            os.makedirs(required_dir, exist_ok=True)
        print(f"\nTip: Created train, val, test subdirectories automatically. Please place corresponding JSON files in them.")

        raise FileNotFoundError("Raw data files missing, please prepare data according to the above instructions.")

    def _parse_json_to_data(self, json_data: dict,
                            fg_node_vocab: dict, edge_vocab: dict,
                            fg_node_embeddings: torch.Tensor,
                            bg_node_vocab: dict, bg_node_embeddings: torch.Tensor,
                            global_vocab: dict, global_embeddings: torch.Tensor,
                            edge_embeddings: torch.Tensor,
                            fg_label_to_category_id_map: dict,
                            bg_label_to_category_id_map: dict, base_label_to_id: dict) -> Data:
        """
        Convert a single JSON scene graph dictionary to a PyG Data object.
        Uses precomputed embeddings directly as node/edge features.
        """
        nodes_data = json_data.get('nodes', [])
        node_id_to_idx = {node['node_id']: i for i, node in enumerate(nodes_data)}
        image_id = json_data.get('image_id', 'unknown')
        for node in nodes_data:
            node_id = node.get('node_id')
            if node_id is None:
                print(f"Warning: Found a node without 'node_id' in image {image_id}. Discarding this graph.")
                return None

        x_label_list = []
        x_desc_list = []
        geometric_features_list = []

        y_visual_nodes_list = []
        node_type_list = []
        node_category_fg_list = []
        node_category_bg_list = []
        for node in nodes_data:
            node_embedding = None
            is_fg = node.get('is_foreground', False) or node.get('node_type') == 'foreground'
            label_str = self._normalize_label(node.get('label', ''))

            if is_fg:
                idx = fg_node_vocab.get(label_str, fg_node_vocab.get("__background_node__", 0))
                feat_label = fg_node_embeddings[idx]

                feat_desc = torch.zeros_like(feat_label)
            else:
                idx = bg_node_vocab.get(label_str, bg_node_vocab.get("__unknown__", 0))
                feat_label = bg_node_embeddings[idx]

                if 'precomputed_description_vec' in node:
                    feat_desc = torch.tensor(node['precomputed_description_vec'], dtype=torch.float)
                else:
                    feat_desc = torch.zeros_like(feat_label)

            x_label_list.append(feat_label)
            x_desc_list.append(feat_desc)
            node_type_list.append(1 if is_fg else 2)

            bbox_raw = node.get('bbox', [[0, 0]] * 4)
            bbox_vector = torch.tensor(bbox_raw, dtype=torch.float).flatten()
            angle = node.get('angle', 0.0)
            angle_vector = torch.tensor([angle], dtype=torch.float)
            geometric_feature = bbox_vector
            geometric_features_list.append(geometric_feature)

            node_id = node.get('node_id')

            label_str = self._normalize_label(node.get('label', ''))
            if is_fg:
                fg_unknown_id = fg_label_to_category_id_map["__unknown__"]
                fg_id = fg_label_to_category_id_map.get(label_str, fg_unknown_id)
                node_category_fg_list.append(fg_id)
                node_category_bg_list.append(-1)
            else:
                bg_unknown_id = bg_label_to_category_id_map["__unknown__"]
                bg_id = bg_label_to_category_id_map.get(label_str, bg_unknown_id)
                node_category_fg_list.append(-1)
                node_category_bg_list.append(bg_id)

        edge_feature_list, source_nodes_idx, target_nodes_idx = [], [], []
        for edge in json_data.get('edges', []):
            if edge['sub_id'] not in node_id_to_idx or edge['ob_id'] not in node_id_to_idx:
                continue

            source_nodes_idx.append(node_id_to_idx[edge['sub_id']])
            target_nodes_idx.append(node_id_to_idx[edge['ob_id']])

            relation = edge.get('semantic_relation', 'None')
            if relation is None or str(relation).lower() == 'none':
                edge_idx = edge_vocab.get("__background_edge__", 0)
            else:
                clean_relation = self._normalize_label(str(relation))
                edge_idx = edge_vocab.get(clean_relation, edge_vocab.get("__background_edge__", 0))

            edge_feature = edge_embeddings[edge_idx]
            edge_feature_list.append(edge_feature)

        base_label_str = self._normalize_label(json_data.get('base_label', '__unknown__'))

        g_idx = global_vocab.get(base_label_str, global_vocab.get("__unknown__", 0))
        c_global_label = global_embeddings[g_idx].unsqueeze(0)

        if 'precomputed_global_desc_vec' in json_data:
            c_global_desc = torch.tensor(json_data['precomputed_global_desc_vec'], dtype=torch.float)
        else:
            c_global_desc = torch.zeros(fg_node_embeddings.shape[1], dtype=torch.float)
        c_global_desc = c_global_desc.unsqueeze(0)

        x = torch.stack(x_label_list, dim=0) if x_label_list else torch.empty((0, fg_node_embeddings.shape[1]),
                                                                              dtype=torch.float)
        x_desc = torch.stack(x_desc_list, dim=0) if x_desc_list else torch.empty((0, fg_node_embeddings.shape[1]),
                                                                                 dtype=torch.float)

        geom_attr = torch.stack(geometric_features_list, dim=0) if geometric_features_list else torch.empty((0, 8),
                                                                                                            dtype=torch.float)

        node_type = torch.tensor(node_type_list, dtype=torch.long)
        y_category = torch.tensor(node_category_fg_list, dtype=torch.long)
        y_category_bg = torch.tensor(node_category_bg_list, dtype=torch.long)

        if not source_nodes_idx:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, edge_embeddings.shape[1]), dtype=torch.float)
        else:
            edge_index = torch.tensor([source_nodes_idx, target_nodes_idx], dtype=torch.long)
            edge_attr = torch.stack(edge_feature_list, dim=0)

        base_label_str = json_data.get('base_label', '__unknown__')
        clean_base_label = self._normalize_label(base_label_str)
        base_label_id = base_label_to_id.get(clean_base_label, base_label_to_id['__unknown__'])
        y_global_category = torch.tensor([base_label_id], dtype=torch.long)

        return Data(
            x=x,x_desc=x_desc, edge_index=edge_index, edge_attr=edge_attr,node_type=node_type,
            geom_attr=geom_attr,c_global=c_global_label,c_global_desc=c_global_desc,image_id=json_data.get('image_id', 'unknown'),
            y_category=y_category, y_category_bg=y_category_bg,
            y_global_category=y_global_category)

    def process(self):
        print("Starting preprocessing for all data splits (train, val, test)...")

        print("Step 1/5: Loading vocabularies and embeddings...")
        try:
            with open(osp.join(self.raw_dir, 'fg_node_vocab.json'), 'r') as f:
                fg_node_vocab = json.load(f)
            with open(osp.join(self.raw_dir, 'relation_vocab.json'), 'r') as f:
                edge_vocab = json.load(f)

            fg_node_embeddings = torch.load(osp.join(self.raw_dir, 'fg_node_embeddings.pt'))
            edge_embeddings = torch.load(osp.join(self.raw_dir, 'relation_embeddings.pt'))

            with open(osp.join(self.raw_dir, 'bg_node_vocab.json'), 'r') as f:
                bg_node_vocab = json.load(f)
            bg_node_embeddings = torch.load(osp.join(self.raw_dir, 'bg_node_embeddings.pt'))

            with open(osp.join(self.raw_dir, 'global_vocab.json'), 'r') as f:
                global_vocab = json.load(f)
            global_embeddings = torch.load(osp.join(self.raw_dir, 'global_embeddings.pt'))

        except FileNotFoundError as e:
            print(f"Error: Cannot find source files! {e}")
            self.download()

        print("Step 2/5: Building graph classification label vocabulary...")
        all_json_paths = sorted(glob(osp.join(self.raw_dir, 'jsons', '*', '*.json')))
        all_base_labels = set()
        for json_path in tqdm(all_json_paths, desc="Scanning base labels"):
            with open(json_path, 'r') as f:
                json_data = json.load(f)
                label = json_data.get('base_label')
                if label:
                    all_base_labels.add(self._normalize_label(label))

        sorted_base_labels = sorted(list(all_base_labels))
        base_label_to_id = {label: i for i, label in enumerate(sorted_base_labels)}
        if "__unknown__" not in base_label_to_id:
            base_label_to_id["__unknown__"] = len(base_label_to_id)

        base_label_artifacts = {
            'map': base_label_to_id,
            'names': sorted_base_labels + (['__unknown__'] if "__unknown__" not in base_label_to_id else [])
        }
        base_label_map_path = osp.join(self.processed_dir, 'base_label_map.json')
        with open(base_label_map_path, 'w') as f:
            json.dump(base_label_artifacts, f, indent=4)

        print(f"Global scene category vocabulary built with {len(base_label_to_id)} categories, saved to {base_label_map_path}")

        print("Step 3/5: Building foreground/background node category vocabularies...")
        all_fg_node_labels, all_bg_node_labels = set(), set()
        for json_path in tqdm(all_json_paths, desc="Scanning FG/BG node labels"):
            with open(json_path, 'r') as f:
                json_data = json.load(f)
                for node in json_data.get('nodes', []):
                    label = node.get('label')
                    if label:
                        clean_label = self._normalize_label(label)
                        is_fg = node.get('is_foreground', False) or node.get('node_type') == 'foreground'
                        if is_fg:
                            all_fg_node_labels.add(clean_label)
                        else:
                            all_bg_node_labels.add(clean_label)

        def create_and_save_artifacts(labels, filename):
            sorted_labels = sorted(list(labels))
            label_map = {label: i for i, label in enumerate(sorted_labels)}
            if "__unknown__" not in label_map:
                label_map["__unknown__"] = len(label_map)
                sorted_labels.append("__unknown__")

            artifacts = {'map': label_map, 'names': sorted_labels}
            path = osp.join(self.processed_dir, filename)
            with open(path, 'w') as f:
                json.dump(artifacts, f, indent=4)
            print(f"Vocabulary '{filename}' built with {len(label_map)} categories, saved.")
            return artifacts

        fg_category_artifacts = create_and_save_artifacts(all_fg_node_labels, 'fg_category_map.json')
        bg_category_artifacts = create_and_save_artifacts(all_bg_node_labels, 'bg_category_map.json')

        fg_node_embeddings = fg_node_embeddings.to(torch.float)
        edge_embeddings = edge_embeddings.to(torch.float)
        bg_node_embeddings = bg_node_embeddings.to(torch.float)
        global_embeddings = global_embeddings.to(torch.float)

        fg_label_to_category_id_map = fg_category_artifacts['map']
        bg_label_to_category_id_map = bg_category_artifacts['map']
        base_label_to_id_map = base_label_artifacts['map']

        for split in ['train', 'val', 'test']:
            json_dir = osp.join(self.raw_dir, 'jsons', split)
            json_paths = sorted(glob(osp.join(json_dir, '*.json')))

            if not json_paths:
                print(f"Warning: No .json files found in '{json_dir}', will generate an empty .pt file for {split} split.")

            data_list = []
            for json_path in tqdm(json_paths, desc=f"Processing {split}"):
                with open(json_path, 'r') as f:
                    json_data = json.load(f)

                image_id = json_data.get('image_id')
                if not image_id:
                    print(f"Warning: JSON file {json_path} missing 'image_id', skipping.")
                    continue

                graph_data = self._parse_json_to_data(
                    json_data,
                    fg_node_vocab, edge_vocab,
                    fg_node_embeddings,
                    bg_node_vocab=bg_node_vocab,
                    bg_node_embeddings=bg_node_embeddings,
                    global_vocab=global_vocab,
                    global_embeddings=global_embeddings,
                    edge_embeddings = edge_embeddings,
                    fg_label_to_category_id_map = fg_label_to_category_id_map,bg_label_to_category_id_map = bg_label_to_category_id_map,
                    base_label_to_id = base_label_to_id_map
                )

                if self.pre_filter is not None and not self.pre_filter(graph_data):
                    continue
                if self.pre_transform is not None:
                    graph_data = self.pre_transform(graph_data)

                data_list.append(graph_data)

            print(f"Step 4/5: Organizing and saving {split}.pt ...")
            torch.save(self.collate(data_list), osp.join(self.processed_dir, f'{split}.pt'))

        print("All data splits processed!")