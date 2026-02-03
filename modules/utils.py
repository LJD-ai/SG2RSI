import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt


def create_spatial_gate_mask(
        sg_geom_attr: torch.Tensor,
        sg_node_mask: torch.Tensor,
        sg_node_type: torch.Tensor,
        target_h: int,
        target_w: int,
        source_img_size: int
) -> torch.Tensor:
    """
    Generate spatial gate mask based on data format.
    - Background node type is 1
    - Foreground node type is 0

    Args:
        sg_geom_attr (torch.Tensor): Node geometric attributes, shape [B, N, 8]. Absolute pixel coordinates.
        sg_node_mask (torch.Tensor): Node validity mask (marks padding), shape [B, N]. 1 for valid.
        sg_node_type (torch.Tensor): Node type ID, shape [B, N]. 0 for foreground, 1 for background.
        target_h (int): Target feature map height.
        target_w (int): Target feature map width.
        source_img_size (int): Original image size.

    Returns:
        torch.Tensor: Spatial gate mask, shape [B, H*W, N].
                      Boolean type, True indicates allowed attention.
    """
    device = sg_geom_attr.device
    batch_size, max_nodes, _ = sg_geom_attr.shape

    final_mask_spatial = torch.zeros(batch_size, target_h, target_w, max_nodes, dtype=torch.bool, device=device)

    for i in range(batch_size):
        # Foreground nodes are sg_node_type == 0 and valid
        valid_foreground_indices = torch.where(
            (sg_node_mask[i] == 1) & (sg_node_type[i] == 1)
        )[0]

        # Background nodes are sg_node_type == 1 and valid
        background_node_idx_list = torch.where(
            (sg_node_mask[i] == 1) & (sg_node_type[i] == 0)
        )[0]

        background_node_idx = background_node_idx_list[0] if len(background_node_idx_list) > 0 else -1

        # Track which pixels are covered by foreground objects
        foreground_coverage = torch.zeros(target_h, target_w, dtype=torch.bool, device=device)

        # Process all valid foreground nodes
        for node_idx in valid_foreground_indices:
            # Get and transform coordinates
            corners_abs = sg_geom_attr[i, node_idx].view(4, 2)
            # Normalize then scale to target size for robustness
            corners_pixel = (corners_abs / source_img_size * torch.tensor([target_w, target_h],
                                                                          device=device)).int().cpu().numpy()

            # Rasterize using OpenCV
            pixel_mask_np = np.zeros((target_h, target_w), dtype=np.uint8)
            cv2.fillPoly(pixel_mask_np, [corners_pixel], 1)
            pixel_mask = torch.from_numpy(pixel_mask_np).to(device=device, dtype=torch.bool)

            # Establish gating relationship: pixels in this region -> this foreground node
            rows, cols = torch.where(pixel_mask)
            final_mask_spatial[i, rows, cols, node_idx] = True

            # Update covered region
            foreground_coverage |= pixel_mask

        # Process background node
        if background_node_idx != -1:
            # "Orphan" pixels are those not covered by any foreground object
            orphan_pixels_mask = ~foreground_coverage
            # Establish gating relationship: orphan pixels -> background node
            rows, cols = torch.where(orphan_pixels_mask)
            final_mask_spatial[i, rows, cols, background_node_idx] = True

    # Flatten to U-Net Transformer expected format [B, H*W, N]
    final_mask_flat = final_mask_spatial.view(batch_size, target_h * target_w, max_nodes)

    return final_mask_flat


def debug_create_spatial_gate_mask():
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Test parameters
    batch_size = 2
    max_nodes = 5
    source_img_size = 800
    target_h, target_w = 64, 64

    # Generate test data
    sg_geom_attr = torch.zeros(batch_size, max_nodes, 8)

    # Sample 0 nodes (5 nodes):
    sg_geom_attr[0, 0] = torch.tensor([100, 100, 300, 100, 300, 300, 100, 300])
    sg_geom_attr[0, 1] = torch.tensor([500, 500, 700, 500, 700, 700, 500, 700])
    sg_geom_attr[0, 2] = torch.tensor([-1, -1, -1, -1, -1, -1, -1, -1])
    sg_geom_attr[0, 3] = torch.tensor([300, 300, 500, 300, 500, 500, 300, 500])
    sg_geom_attr[0, 4] = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0])

    # Sample 1 nodes (5 nodes):
    sg_geom_attr[1, 0] = torch.tensor([-1, -1, -1, -1, -1, -1, -1, -1])
    sg_geom_attr[1, 1] = torch.tensor([50, 100, 400, 100, 400, 700, 50, 700])
    sg_geom_attr[1, 2] = torch.tensor([500, 200, 750, 200, 750, 400, 500, 400])
    sg_geom_attr[1, 3] = torch.tensor([-1, -1, -1, -1, -1, -1, -1, -1])
    sg_geom_attr[1, 4] = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0])

    # Node validity mask: [B, N] (1=valid, 0=invalid)
    sg_node_mask = torch.tensor([
        [1, 1, 0, 1, 1],
        [0, 1, 1, 0, 1]
    ])

    # Node type: [B, N] (0=background, 1/2/3=foreground)
    sg_node_type = torch.tensor([
        [1, 2, 3, 3, 0],
        [1, 1, 2, 3, 0]
    ])

    # Move to device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sg_geom_attr = sg_geom_attr.to(device).float()
    sg_node_mask = sg_node_mask.to(device)
    sg_node_type = sg_node_type.to(device)

    # Execute function
    result_mask = create_spatial_gate_mask(
        sg_geom_attr=sg_geom_attr,
        sg_node_mask=sg_node_mask,
        sg_node_type=sg_node_type,
        target_h=target_h,
        target_w=target_w,
        source_img_size=source_img_size
    )

    # Verify output shape
    print(f"Output shape: {result_mask.shape}")
    expected_shape = (batch_size, target_h * target_w, max_nodes)
    assert result_mask.shape == expected_shape, f"Incorrect output shape, expected {expected_shape}, got {result_mask.shape}"

    # Visualization and verification
    for batch_idx in range(batch_size):
        print(f"\n===== Sample {batch_idx} Verification and Visualization =====")

        # Original image node regions (for comparison)
        source_img = np.ones((source_img_size, source_img_size, 3), dtype=np.uint8) * 255
        valid_foreground_nodes = torch.where(
            (sg_node_mask[batch_idx] == 1) & (sg_node_type[batch_idx] != 0)
        )[0].cpu().numpy()
        background_node = torch.where(
            (sg_node_mask[batch_idx] == 1) & (sg_node_type[batch_idx] == 0)
        )[0].item()

        # Draw valid foreground nodes
        colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0)]
        for node_idx in valid_foreground_nodes:
            corners = sg_geom_attr[batch_idx, node_idx].view(4, 2).cpu().numpy().astype(np.int32)
            cv2.fillPoly(source_img, [corners], colors[node_idx % len(colors)])
            cv2.putText(
                source_img, f"node{node_idx}",
                (corners[0][0], corners[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
            )

        # Target feature map mask visualization
        result_mask_reshaped = result_mask[batch_idx].view(target_h, target_w, max_nodes).cpu().numpy()
        target_mask_vis = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255

        # Draw foreground node masks
        for node_idx in valid_foreground_nodes:
            target_mask_vis[result_mask_reshaped[..., node_idx]] = colors[node_idx % len(colors)]
        # Draw background node mask
        target_mask_vis[result_mask_reshaped[..., background_node]] = (255, 0, 0)

        # Display visualization results
        plt.figure(figsize=(14, 6))
        plt.subplot(121)
        plt.title(f"Sample {batch_idx} - Original Image Node Regions (800x800)")
        plt.imshow(cv2.cvtColor(source_img, cv2.COLOR_BGR2RGB))
        plt.axis('on')

        plt.subplot(122)
        plt.title(f"Sample {batch_idx} - Target Feature Map Mask (64x64)")
        plt.imshow(cv2.cvtColor(target_mask_vis, cv2.COLOR_BGR2RGB))
        plt.axis('on')
        plt.show()

        # Key logic verification
        # Verify invalid node masks are all False
        invalid_nodes = torch.where(sg_node_mask[batch_idx] == 0)[0].cpu().numpy()
        for node_idx in invalid_nodes:
            invalid_mask = result_mask_reshaped[..., node_idx]
            assert not invalid_mask.any(), f"Sample {batch_idx} invalid node {node_idx} has True values"
        print(f"Sample {batch_idx} - Invalid node verification passed (all invalid node masks are False)")

        # Verify background node only covers regions not covered by foreground
        foreground_union = np.zeros((target_h, target_w), dtype=bool)
        for node_idx in valid_foreground_nodes:
            foreground_union |= result_mask_reshaped[..., node_idx]
        background_mask = result_mask_reshaped[..., background_node]
        assert np.logical_and(foreground_union, background_mask).sum() == 0, \
            f"Sample {batch_idx} background and foreground regions overlap"
        print(f"Sample {batch_idx} - Background and foreground no overlap verification passed")

        # Verify all pixels are covered (foreground + background)
        total_coverage = np.logical_or(foreground_union, background_mask).sum()
        expected_coverage = target_h * target_w
        assert total_coverage == expected_coverage, \
            f"Sample {batch_idx} has uncovered pixels ({expected_coverage - total_coverage} pixels)"
        print(f"Sample {batch_idx} - Full pixel coverage verification passed ({total_coverage}/{expected_coverage})")


if __name__ == "__main__":
    debug_create_spatial_gate_mask()