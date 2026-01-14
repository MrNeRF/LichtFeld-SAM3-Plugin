"""SAM 3 Selection Panel.

Provides GUI for text-prompted segmentation using Facebook's SAM 3.
"""

import threading

import lichtfeld as lf


class SAM3Panel:
    """SAM 3 Selection Panel for LichtFeld Studio."""

    panel_label = "SAM 3 Selection"
    panel_space = "SIDE_PANEL"
    panel_order = 15

    def __init__(self):
        self.text_prompt = ""
        self.status = ""
        self.is_processing = False
        self.selected_count = 0

        self.model_loaded = False
        self.is_loading_model = False

    def draw(self, layout):
        """Draw the panel UI."""
        if layout.collapsing_header("Model", default_open=False):
            if self.is_loading_model:
                layout.progress_bar(-1.0, "Loading SAM 3...")
            else:
                status_text = "Loaded" if self.model_loaded else "Not loaded"
                layout.label(f"Status: {status_text}")

                if not self.model_loaded:
                    layout.text_colored(
                        "Requires HuggingFace login",
                        (0.7, 0.7, 0.7, 1.0)
                    )

                if layout.button("Load Model", (0, 28)):
                    self._start_model_load()

        layout.separator()

        if layout.collapsing_header("Text Prompt", default_open=True):
            changed, self.text_prompt = layout.input_text("Prompt", self.text_prompt)
            layout.set_tooltip("Use noun phrases: 'vase', 'person in red shirt', 'the bicycle'")
            layout.text_colored(
                "Tip: Use simple descriptions like 'vase' or 'red car'",
                (0.6, 0.6, 0.6, 1.0)
            )

            layout.spacing()

            if self.is_processing:
                layout.progress_bar(-1.0, "Segmenting...")
            else:
                if layout.button("Segment", (0, 32)):
                    if self.text_prompt.strip():
                        self._start_segmentation()
                    else:
                        self.status = "Enter a prompt first"

        layout.separator()

        if layout.collapsing_header("Results", default_open=True):
            if self.selected_count > 0:
                layout.label(f"Selected: {self.selected_count:,} Gaussians")

                if layout.button("Clear Selection"):
                    self._clear_selection()
            else:
                layout.label("No selection")

        if self.status:
            layout.separator()
            layout.text_colored(self.status, (1.0, 0.8, 0.2, 1.0))

    def _start_model_load(self):
        """Start loading the model in a background thread."""
        if self.is_loading_model:
            return

        self.is_loading_model = True
        self.status = "Loading SAM 3 model..."

        def load_thread():
            try:
                from ..model import get_model
                model = get_model()
                success = model.load()
                self.model_loaded = success
                if success:
                    self.status = "Model loaded"
                else:
                    self.status = "Failed - check HuggingFace login"
            except Exception as e:
                self.status = f"Error: {e}"
                self.model_loaded = False
            finally:
                self.is_loading_model = False

        thread = threading.Thread(target=load_thread, daemon=True)
        thread.start()

    def _start_segmentation(self):
        """Start segmentation in a background thread."""
        if self.is_processing:
            return

        if not self.model_loaded:
            self.status = "Load model first"
            return

        # Capture viewport data on main thread (clones for safe async use)
        render = lf.capture_viewport()
        if render is None:
            self.status = "No viewport render"
            return
        if render.screen_positions is None:
            self.status = "Screen positions not available"
            return

        scene = lf.get_scene()
        if scene is None:
            self.status = "No scene"
            return

        self.is_processing = True
        self.status = "Processing..."

        prompt = self.text_prompt
        image = render.image
        screen_pos = render.screen_positions

        def segment_thread():
            try:
                from ..mapping import segment_with_data

                count = segment_with_data(prompt, image, screen_pos, scene)

                if count is not None:
                    self.selected_count = count
                    self.status = f"Selected {count:,} Gaussians"
                else:
                    self.status = "Segmentation failed"
            except Exception as e:
                self.status = f"Error: {e}"
            finally:
                self.is_processing = False

        thread = threading.Thread(target=segment_thread, daemon=True)
        thread.start()

    def _clear_selection(self):
        """Clear the current selection."""
        scene = lf.get_scene()
        if scene:
            scene.clear_selection()
            self.selected_count = 0
            self.status = "Selection cleared"
