# Installation Guide

## Using UV (Recommended - Fast Installation)

UV is a fast Python package installer. Install dependencies using:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core dependencies
uv pip install -e .

# Install with KPR support (for advanced appearance matching)
uv pip install -e ".[kpr]"

# Install with MMPose support
uv pip install -e ".[mmpose]"

# Install everything (all features)
uv pip install -e ".[all]"
```

## Installation Options

### 1. Core System Only (Minimal)
```bash
uv pip install -e .
```
**Includes:**
- Face detection (SCRFD)
- Face/appearance matching (ArcFace)
- RTMPose for body keypoints
- Basic visualization

### 2. With KPR (Advanced Appearance Matching)
```bash
uv pip install -e ".[kpr]"
```
**Additional features:**
- Keypoint Promptable Re-identification
- Part-based person matching
- Occlusion handling
- Segment Anything Model

### 3. With MMPose (Alternative Pose Estimation)
```bash
uv pip install -e ".[mmpose]"
```
**Additional features:**
- MMPose framework
- MMDetection
- Advanced pose estimation models

### 4. Complete Installation (All Features)
```bash
uv pip install -e ".[all]"
```
**Includes:**
- All KPR features
- All MMPose features
- Development tools (linters, formatters)

## Using pip (Traditional Method)

If you prefer using pip:

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# Install with optional dependencies
pip install -e ".[kpr]"      # KPR support
pip install -e ".[mmpose]"   # MMPose support
pip install -e ".[all]"      # Everything
```

## CUDA/GPU Support

For GPU acceleration, ensure you have:
- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x installed
- cuDNN library

The `onnxruntime-gpu` package is included by default. If you encounter issues, you may need to manually set:

```bash
export LD_LIBRARY_PATH=/path/to/cudnn/lib:$LD_LIBRARY_PATH
```

## Verifying Installation

Test your installation:

```bash
# Check PyTorch CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Check ONNX Runtime GPU
python -c "import onnxruntime as ort; print(f'GPU providers: {ort.get_available_providers()}')"

# Run the system
python main.py --dataset ./data/ubi_data
```

## Troubleshooting

### Issue: ONNX Runtime CUDA not found
```bash
# Install CUDA libraries via conda
conda install cudnn

# Or set LD_LIBRARY_PATH manually
export LD_LIBRARY_PATH=~/miniforge3/lib:$LD_LIBRARY_PATH
```

### Issue: KPR import errors
```bash
# Ensure KPR is properly initialized
cd kpr
python setup.py develop
cd ..
```

### Issue: MMPose installation fails
```bash
# Install mmcv separately
pip install mmcv -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.9/index.html
```

## Environment Migration

To replicate the exact environment on another machine:

```bash
# Export current environment
uv pip freeze > requirements-frozen.txt

# On new machine
uv venv
source .venv/bin/activate
uv pip install -r requirements-frozen.txt
```

Or simply use the pyproject.toml:

```bash
# Clone repository
git clone <repo-url>
cd reidv1

# Install with uv
uv venv
uv pip install -e ".[all]"
```
