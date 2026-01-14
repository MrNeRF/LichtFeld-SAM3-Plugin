# LichtFeld SAM3 Plugin

Segment Anything Model 3 (SAM3) integration for LichtFeld Studio. Enables text-prompted Gaussian selection using Facebook Research's SAM3 model.

## Installation

### Via LichtFeld UI
1. Open LichtFeld Studio
2. Go to Plugins panel
3. Paste the GitHub URL: `https://github.com/MrNeRF/LichtFeld-SAM3-Plugin`
4. Click Install

### Via Python
```python
import lichtfeld as lf
lf.plugins.install("MrNeRF/LichtFeld-SAM3-Plugin")
```

## HuggingFace Authentication

SAM3 is a gated model requiring HuggingFace authentication:

1. Create account at [huggingface.co](https://huggingface.co)
2. Accept the model license at [facebook/sam3](https://huggingface.co/facebook/sam3)
3. Login via CLI:
   ```bash
   huggingface-cli login
   ```

Model weights (~2GB) download automatically on first use.

## Usage

1. Load a Gaussian scene in LichtFeld
2. Open the **SAM 3 Selection** panel
3. Click **Load Model** (first time: downloads weights)
4. Enter a text prompt (e.g., "bicycle", "person", "car")
5. Click **Segment** to select Gaussians matching the prompt

## Dependencies

Installed automatically via uv:
- `sam3>=0.1.2` - Facebook Research SAM3
- `torch>=2.0.0` - PyTorch with CUDA
- `numpy>=1.26.0`

Transitive dependencies (auto-resolved): huggingface-hub, pillow, opencv-python, timm, einops, etc.

## License

GPL-3.0-or-later
