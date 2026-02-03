import importlib

import torch
import numpy as np
from collections import abc
from einops import rearrange
from functools import partial

import multiprocessing as mp
from threading import Thread
from queue import Queue

from inspect import isfunction
from PIL import Image, ImageDraw, ImageFont
import json
import os

_sg_log_cache = {}


def find_closest_node_ids(batch_node_embeddings, vocab_embeddings):
    """
    Find the closest node IDs in vocabulary embeddings for a batch of node embeddings.
    """
    vocab_embeddings = vocab_embeddings.to(batch_node_embeddings)

    batch_embeds_norm = torch.nn.functional.normalize(batch_node_embeddings, p=2, dim=-1)
    vocab_embeds_norm = torch.nn.functional.normalize(vocab_embeddings, p=2, dim=-1)

    similarity_matrix = torch.matmul(batch_embeds_norm, vocab_embeds_norm.t())
    closest_ids = torch.argmax(similarity_matrix, dim=-1)

    return closest_ids


def log_sg_as_image(sg_nodes_embeds, sg_geom, sg_edge_index, sg_node_mask,
                    img_size=(800, 800), point_radius=10, line_width=3, font_size=15):
    """
    Scene graph visualization function with automatic caching.
    """
    global _sg_log_cache

    if 'vocab_embeddings' not in _sg_log_cache:
        print("First time calling log_sg_as_image. Loading and caching vocabulary files...")
        try:
            vocab_dir = '/path/to/RemoteScence/raw'

            # Load embedding vectors
            embeddings_path = os.path.join(vocab_dir, 'object_embeddings.pt')
            vocab_embeddings = torch.load(embeddings_path, map_location=sg_nodes_embeds.device)
            _sg_log_cache['vocab_embeddings'] = vocab_embeddings

            # Load vocabulary for reverse mapping (ID -> name)
            vocab_path = os.path.join(vocab_dir, 'object_vocab.json')
            with open(vocab_path, 'r') as f:
                node_to_idx = json.load(f)

            # Create reverse mapping ID -> name
            category_map = {}
            for key, idx in node_to_idx.items():
                label = key.split('|')[0]
                category_map[idx] = label
            _sg_log_cache['category_map'] = category_map

            print("Vocabulary files loaded and cached successfully.")

        except FileNotFoundError as e:
            print(f"Error: Could not find vocabulary files for scene graph logging: {e}")
            print("Scene graph visualization will be disabled.")
            _sg_log_cache['load_failed'] = True
            return torch.zeros(sg_nodes_embeds.shape[0], 3, img_size[0], img_size[1])

    # If loading failed, return blank image
    if _sg_log_cache.get('load_failed', False):
        return torch.zeros(sg_nodes_embeds.shape[0], 3, img_size[0], img_size[1])

    # Get data from cache
    vocab_embeddings = _sg_log_cache['vocab_embeddings']
    category_map = _sg_log_cache['category_map']

    # Reverse lookup node IDs from embeddings
    sg_node_ids = find_closest_node_ids(sg_nodes_embeds.to(vocab_embeddings.device), vocab_embeddings)

    # Draw images
    B = sg_node_ids.shape[0]
    images = []

    try:
        font = ImageFont.truetype('data/DejaVuSans.ttf', size=font_size)
    except IOError:
        font = ImageFont.load_default()

    for i in range(B):
        img = Image.new("RGB", img_size, color="white")
        draw = ImageDraw.Draw(img)
        node_ids, geom, edge_index, node_mask = sg_node_ids[i].cpu(), sg_geom[i].cpu(), sg_edge_index[i].cpu(), \
        sg_node_mask[i].cpu()
        valid_node_indices = torch.where(node_mask == 1)[0]

        if len(valid_node_indices) > 0:
            for j in range(edge_index.shape[1]):
                u, v = edge_index[0, j], edge_index[1, j]
                if u in valid_node_indices and v in valid_node_indices:
                    start_center = (geom[u][:2] + geom[u][4:6]) / 2.0
                    end_center = (geom[v][:2] + geom[v][4:6]) / 2.0
                    draw.line([tuple(start_center), tuple(end_center)], fill="gray", width=line_width)

            for node_idx in valid_node_indices:
                bbox = geom[node_idx].numpy()
                draw.polygon([bbox[0], bbox[1], bbox[2], bbox[3], bbox[4], bbox[5], bbox[6], bbox[7]],
                             outline="skyblue", width=line_width)
                category_id = int(node_ids[node_idx])
                label = category_map.get(category_id, f"ID:{category_id}")
                text_pos = (bbox[0], bbox[1] - font_size - 2)
                draw.text(text_pos, label, fill="black", font=font)

        img_np = np.array(img).transpose(2, 0, 1) / 127.5 - 1.0
        images.append(img_np)

    images = np.stack(images)
    return torch.tensor(images)


def log_txt_as_img(wh, xc, size=10):
    # wh a tuple of (width, height)
    # xc a list of captions to plot
    b = len(xc)
    txts = list()
    for bi in range(b):
        txt = Image.new("RGB", wh, color="white")
        draw = ImageDraw.Draw(txt)
        font = ImageFont.truetype('data/DejaVuSans.ttf', size=size)
        nc = int(40 * (wh[0] / 256))
        lines = "\n".join(xc[bi][start:start + nc] for start in range(0, len(xc[bi]), nc))

        try:
            draw.text((0, 0), lines, fill="black", font=font)
        except UnicodeEncodeError:
            print("Cant encode string for logging. Skipping.")

        txt = np.array(txt).transpose(2, 0, 1) / 127.5 - 1.0
        txts.append(txt)
    txts = np.stack(txts)
    txts = torch.tensor(txts)
    return txts


def log_bbox_as_image(bboxes, img_size=(512, 512), bbox_color=(255, 0, 0), bbox_width=3):
    """
    Convert bbox information into images.

    Args:
    - bboxes (torch.Tensor): Tensor of shape [B, N, 4] representing B bounding boxes with N coordinates (x1, y1, x2, y2).
      If shape is [B, N, 8], the format is [x_left_top, y_left_top, x_right_top, y_right_top, x_right_bottom, y_right_bottom, x_left_bottom, y_left_bottom] (rotated).
    - img_size (tuple): Size of the output image (width, height).
    - bbox_color (tuple): Color of the bounding box.
    - bbox_width (int): Width of the bounding box.

    Returns:
    - images (list): List of images with bounding boxes.
    """
    B, N, num_coords = bboxes.shape
    images = []

    for i in range(B):
        img = Image.new("RGB", img_size, color="white")
        draw = ImageDraw.Draw(img)

        for j in range(N):
            # bbox = bboxes[i, j].cpu().numpy() * np.array([img_size[0], img_size[1], img_size[0], img_size[1]])
            if num_coords == 4:
                # Axis-aligned bounding box
                bbox = bboxes[i, j].cpu().numpy() * np.array([img_size[0], img_size[1], img_size[0], img_size[1]])
                # bbox = (bbox / 64) * np.array([img_size[0], img_size[1], img_size[0], img_size[1]])
                bbox = bbox / 64
                bbox = bbox.astype(int)
                draw.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline=bbox_color, width=bbox_width)
            elif num_coords == 8:
                # Rotated bounding box
                bbox = bboxes[i, j].cpu().numpy() * np.array([img_size[0], img_size[1]] * 4)
                # bbox = (bbox / 64) * np.array([img_size[0], img_size[1]] * 4)
                bbox = bbox / 64
                bbox = bbox.astype(int)
                draw.polygon([bbox[0], bbox[1], bbox[2], bbox[3], bbox[4], bbox[5], bbox[6], bbox[7]],
                             outline=bbox_color, width=bbox_width)

        img = np.array(img).transpose(2, 0, 1) / 127.5 - 1.0
        images.append(img)

    images = np.stack(images)
    images = torch.tensor(images)

    return images


def ismap(x):
    if not isinstance(x, torch.Tensor):
        return False
    return (len(x.shape) == 4) and (x.shape[1] > 3)


def isimage(x):
    if not isinstance(x, torch.Tensor):
        return False
    return (len(x.shape) == 4) and (x.shape[1] == 3 or x.shape[1] == 1)


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def mean_flat(tensor):
    """
    https://github.com/openai/guided-diffusion/blob/27c20a8fab9cb472df5d6bdd6c8d11c8f430b924/guided_diffusion/nn.py#L86
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def count_params(model, verbose=False):
    total_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"{model.__class__.__name__} has {total_params * 1.e-6:.2f} M params.")
    return total_params


def instantiate_from_config(config):
    if not "target" in config:
        if config == '__is_first_stage__':
            return None
        elif config == "__is_unconditional__":
            return None
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def _do_parallel_data_prefetch(func, Q, data, idx, idx_to_fn=False):
    # create dummy dataset instance

    # run prefetching
    if idx_to_fn:
        res = func(data, worker_id=idx)
    else:
        res = func(data)
    Q.put([idx, res])
    Q.put("Done")


def parallel_data_prefetch(
        func: callable, data, n_proc, target_data_type="ndarray", cpu_intensive=True, use_worker_id=False
):
    # if target_data_type not in ["ndarray", "list"]:
    #     raise ValueError(
    #         "Data, which is passed to parallel_data_prefetch has to be either of type list or ndarray."
    #     )
    if isinstance(data, np.ndarray) and target_data_type == "list":
        raise ValueError("list expected but function got ndarray.")
    elif isinstance(data, abc.Iterable):
        if isinstance(data, dict):
            print(
                f'WARNING:"data" argument passed to parallel_data_prefetch is a dict: Using only its values and disregarding keys.'
            )
            data = list(data.values())
        if target_data_type == "ndarray":
            data = np.asarray(data)
        else:
            data = list(data)
    else:
        raise TypeError(
            f"The data, that shall be processed parallel has to be either an np.ndarray or an Iterable, but is actually {type(data)}."
        )

    if cpu_intensive:
        Q = mp.Queue(1000)
        proc = mp.Process
    else:
        Q = Queue(1000)
        proc = Thread
    # spawn processes
    if target_data_type == "ndarray":
        arguments = [
            [func, Q, part, i, use_worker_id]
            for i, part in enumerate(np.array_split(data, n_proc))
        ]
    else:
        step = (
            int(len(data) / n_proc + 1)
            if len(data) % n_proc != 0
            else int(len(data) / n_proc)
        )
        arguments = [
            [func, Q, part, i, use_worker_id]
            for i, part in enumerate(
                [data[i: i + step] for i in range(0, len(data), step)]
            )
        ]
    processes = []
    for i in range(n_proc):
        p = proc(target=_do_parallel_data_prefetch, args=arguments[i])
        processes += [p]

    # start processes
    print(f"Start prefetching...")
    import time

    start = time.time()
    gather_res = [[] for _ in range(n_proc)]
    try:
        for p in processes:
            p.start()

        k = 0
        while k < n_proc:
            # get result
            res = Q.get()
            if res == "Done":
                k += 1
            else:
                gather_res[res[0]] = res[1]

    except Exception as e:
        print("Exception: ", e)
        for p in processes:
            p.terminate()

        raise e
    finally:
        for p in processes:
            p.join()
        print(f"Prefetching complete. [{time.time() - start} sec.]")

    if target_data_type == 'ndarray':
        if not isinstance(gather_res[0], np.ndarray):
            return np.concatenate([np.asarray(r) for r in gather_res], axis=0)

        # order outputs
        return np.concatenate(gather_res, axis=0)
    elif target_data_type == 'list':
        out = []
        for r in gather_res:
            out.extend(r)
        return out
    else:
        return gather_res