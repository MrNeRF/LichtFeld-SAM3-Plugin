"""SAM 3 Model Wrapper.

Provides lazy loading and inference for SAM 3 models from Facebook Research.
Requires HuggingFace authentication for gated model access.
"""

from typing import Optional
import numpy as np
import sys
from pathlib import Path

import lichtfeld as lf

# Add plugin's venv site-packages to path for sam3 import
_plugin_dir = Path(__file__).parent
_plugin_venv = _plugin_dir / ".venv" / "lib" / "python3.12" / "site-packages"
if _plugin_venv.exists() and str(_plugin_venv) not in sys.path:
    sys.path.insert(0, str(_plugin_venv))


def _check_sam3():
    """Check if sam3 is available (lazy check)."""
    try:
        import sam3
        return True
    except ImportError:
        return False


class SAM3Model:
    """Singleton wrapper for SAM 3 model."""

    _instance: Optional["SAM3Model"] = None
    _model = None
    _processor = None
    _loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get(cls) -> "SAM3Model":
        """Get or create the SAM 3 model instance."""
        instance = cls()
        if not _check_sam3():
            raise RuntimeError(
                "sam3 not installed. Install with: uv pip install sam3"
            )
        return instance

    def load(self, variant: str = "default") -> bool:
        """Load the SAM 3 model.

        Note: SAM 3 requires HuggingFace authentication. Run:
            huggingface-cli login
        And accept the license at: https://huggingface.co/facebook/sam3
        """
        if not _check_sam3():
            lf.log.error("sam3 not installed")
            return False

        if self._loaded and self._processor is not None:
            return True

        try:
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            lf.log.info("Loading SAM 3 model from HuggingFace...")
            self._model = build_sam3_image_model(
                device='cuda',
                load_from_HF=True,
                enable_segmentation=True,
            )
            self._processor = Sam3Processor(self._model, device='cuda', confidence_threshold=0.3)
            self._loaded = True
            lf.log.info("SAM 3 model loaded successfully")
            return True
        except Exception as e:
            error_msg = str(e)
            if "GatedRepoError" in error_msg or "401" in error_msg:
                lf.log.error(
                    "SAM 3 requires HuggingFace auth. Run: huggingface-cli login\n"
                    "And accept license at: https://huggingface.co/facebook/sam3"
                )
            else:
                lf.log.error(f"Failed to load SAM 3 model: {e}")
            self._model = None
            self._processor = None
            self._loaded = False
            return False

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded and self._processor is not None

    @classmethod
    def unload(cls):
        """Reset singleton state for reload.

        Note: We don't aggressively free GPU memory here because PyTorch
        and the main app share CUDA context. Aggressive cleanup can corrupt
        shared state. Instead, just reset references and let GC handle it.
        """
        if cls._instance is not None:
            cls._instance._model = None
            cls._instance._processor = None
            cls._instance._loaded = False
            cls._instance = None

        global _sam_model
        _sam_model = None
        lf.log.info("SAM3 model unloaded")

    def segment_text(self, image: np.ndarray, prompt: str) -> Optional[np.ndarray]:
        """Segment image using text prompt.

        Args:
            image: RGB image as numpy array [H, W, 3] uint8
            prompt: Text description of what to segment

        Returns:
            Binary mask [H, W] as bool, or None on failure
        """
        if self._processor is None:
            lf.log.error("SAM 3 model not loaded")
            return None

        try:
            from PIL import Image

            # Convert numpy to PIL Image
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            pil_image = Image.fromarray(image)
            height, width = image.shape[:2]

            # SAM3 expects simple noun phrases, not instructions
            clean_prompt = prompt.lower().strip()
            for prefix in ["select the ", "select ", "find the ", "find ", "segment the ", "segment ",
                          "highlight the ", "highlight ", "show the ", "show ", "get the ", "get "]:
                if clean_prompt.startswith(prefix):
                    clean_prompt = clean_prompt[len(prefix):]
                    break
            if clean_prompt != prompt.lower().strip():
                lf.log.info(f"Cleaned prompt: '{prompt}' -> '{clean_prompt}'")
            prompt = clean_prompt

            # Run SAM3 processor
            state = self._processor.set_image(pil_image)
            state = self._processor.set_text_prompt(prompt, state)

            # Extract masks from state - combine all instances
            if 'masks' in state and state['masks'].numel() > 0:
                # masks shape: [N, 1, H, W] - combine all N instances
                all_masks = state['masks'][:, 0]  # [N, H, W]
                combined = all_masks.any(dim=0).cpu().numpy()  # [H, W]
                num_instances = all_masks.shape[0]
                # Cleanup large tensors
                del state, all_masks
                lf.log.info(f"Found {num_instances} instance(s) for: {prompt}")
                return combined
            else:
                lf.log.warn(f"No segmentation found for: {prompt}")
                del state
                return np.zeros((height, width), dtype=bool)

        except Exception as e:
            lf.log.error(f"SAM 3 segmentation failed: {e}")
            return None
        finally:
            # Force CUDA memory cleanup
            import torch
            torch.cuda.empty_cache()


# Global instance
_sam_model: Optional[SAM3Model] = None


def get_model() -> SAM3Model:
    """Get the global SAM 3 model instance."""
    global _sam_model
    if _sam_model is None:
        _sam_model = SAM3Model.get()
    return _sam_model
