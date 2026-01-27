Of course. Here is a comprehensive `README.md` file for your DIOR-SG dataset, written entirely in English. It includes the updated directory structure with the `splits` folder and is formatted with copy-paste-friendly code blocks.

---

# DIOR-SG: A Scene Graph Dataset for Remote Sensing with Structured Background Nodes

## Table of Contents
- [About The Dataset](#about-the-dataset)
- [Key Features](#key-features)
- [Dataset Statistics](#dataset-statistics)
- [Data Structure](#data-structure)
- [Construction Pipeline](#construction-pipeline)
- [Directory Structure](#directory-structure)
- [Usage Example](#usage-example)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## About The Dataset

**DIOR-SG** is a novel Scene Graph (SG) dataset specifically designed for remote sensing (RS) image generation and understanding. Built upon the well-established [DIOR](https://gcheng-nwpu.github.io/dataset/dior.html) dataset, its primary innovation is the introduction of **Structured Background Nodes**.

In traditional scene graph datasets, the background is often overlooked or treated as a single, simple label. However, in remote sensing imagery, the background (e.g., mountains, rivers, desert) is not just a container for foreground objects but a critical component that provides essential context and significantly influences the scene's overall layout and realism. DIOR-SG addresses this gap by explicitly modeling the background as a first-class node in the scene graph, endowing it with rich semantic and structural information.

This dataset is designed to advance research in areas such as scene-graph-to-image (SG2I) generation, context-aware text-to-image synthesis, remote sensing image captioning, and comprehensive scene understanding.

## Key Features

*   **Structured Background Nodes**: Every scene graph includes a special background node with not only a base label but also a fine-grained label, constituent components, and a relational description. This provides an unprecedented level of control for context-aware image generation.
*   **Rich Relational Annotations**: The dataset annotates relationships between foreground-foreground (FG-FG) objects as well as crucial background-foreground (BG-FG) interactions, including both topological (`contain`) and semantic (`provides the setting for`) relations.
*   **Hierarchical Scene Descriptions**: Each image is annotated with three levels of text: a `base_label`, a `fine_grained_label`, and a `global_description`, supporting multi-level text-to-image and image-to-text tasks.
*   **Designed for Generation Tasks**: All annotations, including rotated bounding boxes, angles, relationships, and descriptions, are structured to serve as comprehensive inputs for scene graph-to-image generation models.
*   **Large-scale and Diverse**: The dataset contains over 23,000 images, encompassing 20 foreground categories and 29 background categories, forming more than 623,000 relationship triplets.

## Dataset Statistics

| Metric                       | Count     |
| :--------------------------- | :-------- |
| Total Images                 | 23,097    |
| Total Relationship Triplets  | 623,255   |
| Total Foreground Object Nodes| 190,205   |
| Total Background Nodes       | 23,097    |
| Number of Foreground Classes | 20        |
| Number of Background Classes | 29        |

## Data Structure

The annotations for DIOR-SG are provided in `JSON` format, with one file per image. The structure is as follows:

```json
{
    "image_id": "00001",
    "image_size": {
        "width": 800,
        "height": 800
    },
    "nodes": [
        {
            "node_id": "0",
            "label": "golffield",
            "node_type": "foreground",
            "bbox": [
                [133, 237],
                [684, 237],
                [684, 672],
                [133, 672]
            ],
            "angle": 0.0
        },
        {
            "node_id": "B_0",
            "label": "Mountain",
            "node_type": "background",
            "bbox": [
                [0, 800],
                [800, 800],
                [800, 0],
                [0, 0]
            ],
            "angle": 0.0,
            "fine_grained_label": "Mountain River Landscape",
            "components": [
                "mountain range",
                "river",
                "landscape"
            ],
            "relationship_description": "A landscape dominated by a mountain range and a winding river."
        }
    ],
    "edges": [
        {
            "sub_id": "B_0",
            "ob_id": "0",
            "tuopu_relation": "contain",
            "semantic_relation": "provides the setting for"
        },
        {
            "sub_id": "0",
            "ob_id": "B_0",
            "tuopu_relation": "is contained",
            "semantic_relation": "is located in"
        }
    ],
    "scale": 4.0,
    "base_label": "GolfCourse",
    "fine_grained_label": "Golf Course in a Mountainous Landscape",
    "global_description": "An aerial view of a single golf field located in a vast landscape that features a rugged mountain range and a winding river."
}
```

**Field Descriptions:**

*   `image_id`: A unique identifier for the image.
*   `image_size`: The original width and height of the image.
*   `nodes`: A list of all nodes in the scene.
    *   `node_id`: A unique ID for the node. Background node IDs are prefixed with `B_`.
    *   `label`: The base category label of the node.
    *   `node_type`: The node's type, either `foreground` or `background`.
    *   `bbox`: The rotated bounding box, defined by four corner points `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]`. For background nodes, this covers the entire image.
    *   `angle`: The rotation angle of the bounding box in degrees.
    *   `fine_grained_label` (Background only): A more specific description of the background.
    *   `components` (Background only): A list of key elements that constitute the background.
    *   `relationship_description` (Background only): A natural language sentence describing the background's internal composition.
*   `edges`: A list describing the relationships between nodes.
    *   `sub_id`: The subject node ID of the relationship.
    *   `ob_id`: The object node ID of the relationship.
    *   `tuopu_relation`: The topological/spatial relationship (e.g., `contain`, `is contained`, `overlap`).
    *   `semantic_relation`: The semantic relationship describing functional or contextual ties (e.g., `provides the setting for`, `is located in`).
*   `scale`: The ground sample distance (GSD) of the image in meters/pixel.
*   `base_label`: The base scene-level category for the entire image.
*   `fine_grained_label`: A more detailed scene-level description.
*   `global_description`: A comprehensive natural language description of the entire image scene.

## Construction Pipeline

DIOR-SG was built using a sophisticated, automated annotation pipeline to ensure high quality and consistency.

1.  **Node Construction**
    *   **Foreground Nodes**: We directly adopted the 20 object class annotations from the original DIOR dataset.
    *   **Background Nodes**:
        1.  **Background Isolation**: An inpainting model ([LaMa](https://github.com/advimacs/lama)) was used to remove all foreground objects, isolating the pure background.
        2.  **Description Generation**: The resulting background image was fed into a Vision-Language Model (VLM) to generate a detailed natural language description.
        3.  **Structured Parsing**: A Large Language Model (LLM, e.g., Gemini) parsed this description into a structured background node, populating fields like `label`, `fine_grained_label`, and `components`.
        4.  **Automated Verification**: To ensure accuracy, a pre-trained classifier independently predicted the background category. If its prediction conflicted with the LLM's output, the system would trigger regeneration until consensus was achieved.

2.  **Relationship Construction**
    *   **Foreground-Foreground (FG-FG) Relations**: Initial spatial relations were derived geometrically from bounding boxes and then refined by an LLM into specific categories from a predefined vocabulary.
    *   **Background-Foreground (BG-FG) Relations**: The LLM directly inferred the most appropriate topological and semantic relationships based on the semantic categories of the background and foreground nodes.

## Directory Structure

After downloading and unzipping the dataset, you will find the following directory structure:

```
DIOR-SG/
├── images/
│   ├── 00001.jpg
│   ├── 00002.jpg
│   └── ...
├── annotations/
│   ├── 00001.json
│   ├── 00002.json
│   └── ...
├── splits/
│   ├── train.txt
│   ├── test.txt
│   └── val.txt
├── README.md
└── LICENSE
```

*   `images/`: Contains all remote sensing images in `.jpg` format.
*   `annotations/`: Contains all scene graph annotations in `.json` format, with filenames corresponding to the images.
*   `splits/`: Contains text files listing the `image_id`s for each data split (training, testing, and validation).

## Usage Example

You can use the following Python snippet to load and parse an annotation file.

```python
import json
import os

def load_dior_sg_annotation(annotation_path):
    """Loads and prints information from a single DIOR-SG annotation file."""
    if not os.path.exists(annotation_path):
        print(f"Error: Annotation file not found at {annotation_path}")
        return None
    
    with open(annotation_path, 'r') as f:
        data = json.load(f)
    
    return data

if __name__ == '__main__':
    # Assuming the dataset root is ./DIOR-SG
    annotation_file = './DIOR-SG/annotations/00001.json'
    
    sg_data = load_dior_sg_annotation(annotation_file)
    
    if sg_data:
        print(f"--- Image ID: {sg_data['image_id']} ---")
        print(f"Global Description: {sg_data['global_description']}\n")
        
        print(f"Scene contains {len(sg_data['nodes'])} nodes:")
        for node in sg_data['nodes']:
            print(f"  - Node ID: {node['node_id']}, Type: {node['node_type']}, Label: {node['label']}")
            if node['node_type'] == 'background':
                print(f"    Components: {', '.join(node['components'])}")
        
        print(f"\nScene contains {len(sg_data['edges'])} edges:")
        for edge in sg_data['edges']:
            print(f"  - Edge: {edge['sub_id']} -> {edge['ob_id']}")
            print(f"    Topological Relation: {edge['tuopu_relation']}")
            print(f"    Semantic Relation: {edge['semantic_relation']}")

```

## License

This dataset is available under the [Creative Commons BY-NC-SA 4.0 License](https://creativecommons.org/licenses/by-nc-sa/4.0/). It is intended for **non-commercial academic research purposes only**.

## Acknowledgments

*   The creation of this dataset was made possible by the original [DIOR](https://gcheng-nwpu.github.io/dataset/dior.html) dataset. We extend our sincere gratitude to its creators.
*   We also acknowledge the support of open-source models and tools, including [LaMa](https://github.com/advimacs/lama) and Google's Gemini, which were instrumental in the automated construction pipeline.
