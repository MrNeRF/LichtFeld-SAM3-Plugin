"""SAM 3 Plugin for LichtFeld Studio.

Provides text-prompted 2D segmentation that maps to 3D Gaussian selection.
"""

import lichtfeld as lf

_panel = None


def _segment_by_text_handler(args: dict, ctx) -> dict:
    """Capability handler for text-based segmentation."""
    prompt = args.get("prompt", "")
    if not prompt:
        return {"success": False, "error": "Missing 'prompt' argument"}

    from .mapping import segment_viewport
    result = segment_viewport(prompt)
    if result is None:
        return {"success": False, "error": "Segmentation failed"}

    return {"success": True, "selected_count": result}


def on_load():
    """Called when plugin is loaded."""
    global _panel
    from .panels.sam_panel import SAM3Panel

    _panel = SAM3Panel
    lf.plugins.register_panel(SAM3Panel)

    try:
        lf.plugins.register_capability(
            "selection.by_text",
            _segment_by_text_handler,
            description="Select Gaussians matching text description using SAM3",
            schema={
                "properties": {"prompt": {"type": "string", "description": "Text description (e.g., 'the vase')"}},
                "required": ["prompt"],
            },
            plugin_name="sam3",
        )
        lf.log.info("SAM 3 capability registered")
    except Exception as e:
        lf.log.error(f"Failed to register capability: {e}")

    lf.log.info("SAM 3 plugin loaded")


def on_unload():
    """Called when plugin is unloaded."""
    global _panel
    if _panel:
        lf.plugins.unregister_panel(_panel)
        _panel = None

    # Note: We intentionally DON'T unload the model here.
    # PyTorch and LichtFeld share CUDA context, and triggering
    # PyTorch cleanup (even indirectly via GC) corrupts rendering.
    # The model will persist in memory until full app shutdown.
    lf.log.info("SAM 3 plugin unloaded (model kept in memory)")
