"""2D to 3D Gaussian Mapping.

Maps 2D segmentation masks to 3D Gaussian selection using screen positions.
"""

from typing import Optional
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import lichtfeld as lf


def map_2d_mask_to_gaussians(
    mask_2d: np.ndarray,
    screen_positions: "lf.Tensor",
    width: int,
    height: int,
) -> Optional["lf.Tensor"]:
    """Map 2D segmentation mask to 3D Gaussian selection.

    Args:
        mask_2d: Binary mask [H, W] as bool numpy array
        screen_positions: Screen-space position of each Gaussian [N, 2] on CUDA
        width: Render width in pixels
        height: Render height in pixels

    Returns:
        Selection mask tensor [N] uint8 on CUDA, or None on failure
    """
    if not HAS_TORCH:
        lf.log.error("PyTorch not installed, required for 2D-3D mapping")
        return None

    try:
        N = screen_positions.shape[0]

        # Convert screen positions to PyTorch via DLPack
        pos_torch = torch.from_dlpack(screen_positions)  # [N, 2]

        # Convert mask to torch tensor on same device
        mask_torch = torch.from_numpy(mask_2d).to(pos_torch.device)

        # Round to integer pixel coordinates
        px = pos_torch[:, 0].long()
        py = pos_torch[:, 1].long()

        # Check which Gaussians are in frame
        in_frame = (
            (pos_torch[:, 0] >= 0) &
            (pos_torch[:, 0] < width) &
            (pos_torch[:, 1] >= 0) &
            (pos_torch[:, 1] < height)
        )

        # Clamp to valid range for indexing
        px_clamped = px.clamp(0, width - 1)
        py_clamped = py.clamp(0, height - 1)

        # Create selection mask
        selection = torch.zeros(N, dtype=torch.uint8, device=pos_torch.device)

        # Select Gaussians whose screen position falls within the 2D mask
        in_frame_indices = torch.where(in_frame)[0]
        mask_values = mask_torch[py_clamped[in_frame_indices], px_clamped[in_frame_indices]]
        selection[in_frame_indices] = mask_values.to(torch.uint8)

        # Convert back to lichtfeld Tensor
        return lf.Tensor.from_dlpack(selection)

    except Exception as e:
        lf.log.error(f"2D-3D mapping failed: {e}")
        return None


def segment_with_data(prompt: str, image: "lf.Tensor", screen_pos: "lf.Tensor", scene) -> Optional[int]:
    """Segment using pre-captured viewport data.

    Args:
        prompt: Text description of what to select
        image: Viewport image tensor [H, W, 3]
        screen_pos: Screen positions tensor [N, 2]
        scene: Scene to apply selection to

    Returns:
        Number of selected Gaussians, or None on failure
    """
    from .model import get_model

    sam = get_model()
    if not sam.is_loaded():
        lf.log.info("Loading SAM 3 model...")
        if not sam.load():
            return None

    # Convert image to numpy for SAM
    image_np = image.numpy()
    if image_np.dtype != np.uint8:
        image_np = (image_np * 255).astype(np.uint8)

    # Segment with SAM 3
    mask_2d = sam.segment_text(image_np, prompt)
    if mask_2d is None:
        return None

    # Map to 3D Gaussians
    height, width = mask_2d.shape
    selection = map_2d_mask_to_gaussians(mask_2d, screen_pos, width, height)
    if selection is None:
        return None

    # Apply selection to scene (auto-invalidates for UI update)
    scene.set_selection_mask(selection)

    # Count selected
    count = int(torch.from_dlpack(selection).sum().item())
    lf.log.info(f"Selected {count} Gaussians for: {prompt}")

    # Switch to selection tool so user can continue editing
    if count > 0:
        lf.ui.set_tool("selection")

    return count


def segment_viewport(prompt: str) -> Optional[int]:
    """Segment current viewport by text prompt and select Gaussians.

    Args:
        prompt: Text description of what to select

    Returns:
        Number of selected Gaussians, or None on failure
    """
    scene = lf.get_scene()
    if scene is None:
        lf.log.error("No scene available")
        return None

    render = lf.get_viewport_render()
    if render is None:
        lf.log.error("No viewport render available")
        return None

    if render.screen_positions is None:
        lf.log.error("Screen positions not available")
        return None

    return segment_with_data(prompt, render.image, render.screen_positions, scene)
