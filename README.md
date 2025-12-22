# Pneumothorax Segmentation with Swin-UNet

Automated pneumothorax detection and segmentation in chest X-ray images using Swin Transformer-based U-Net architectures.

## 📋 Overview

This project implements a medical image segmentation pipeline for pneumothorax detection using deep learning. The main model is Swin-UNet, which combines Swin Transformers with U-Net architecture for accurate segmentation.

### Key Features
- **Swin-UNet**: Advanced transformer-based segmentation model
- **Multiple Models**: UNet, Swin-UNet, and baseline models
- **Various Loss Functions**: BCE, Dice, Mixed, Focal, and more
- **TensorBoard Integration**: Training monitoring and visualization

## 📊 Dataset

Download the dataset from Kaggle:
**https://www.kaggle.com/datasets/vbookshelf/pneumothorax-chest-xray-images-and-masks**

### Quick Download
```bash
# Install Kaggle API
pip install kaggle

# Setup credentials (get kaggle.json from your Kaggle account settings)
mkdir ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
mkdir data
kaggle datasets download -d vbookshelf/pneumothorax-chest-xray-images-and-masks -p data
cd data && unzip pneumothorax-chest-xray-images-and-masks.zip
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Conda (recommended)
- CUDA-capable GPU (recommended)

### Installation
```bash
# Clone repository
git clone https://github.com/atharva508/Pneumothorax-Segmentation
cd Pneumothorax-Segmentation

# Create conda environment
conda create -n pneumothorax python=3.8
conda activate pneumothorax

# Install dependencies
pip install -r requirements.txt
```

### Training
```bash
# Basic training
python code/run.py swin-unet --train-dir ./data --n_epochs 100

# Or use the script
chmod +x run.sh
./run.sh
```

### Monitoring
```bash
tensorboard --logdir tensorboard/
```

## ⚙️ Configuration

### Available Models
- `swin-unet`: Swin Transformer U-Net (recommended)
- `unet`: Standard U-Net
- `baseline-*`: Various baseline models

### Key Arguments
- `--train-dir`: Path to dataset directory
- `--n_epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 8)
- `--loss`: Loss function (bce, dice, mixed, focal, etc.)
- `--model-type`: For swin-unet - `small` or `base`

### Example Commands
```bash
# Quick training
python code/run.py swin-unet --train-dir ./data

# Custom configuration
python code/run.py swin-unet --train-dir ./data --loss mixed --n_epochs 200 --batch_size 16
```

## 📈 Results
- **Dice Score**: ~0.85-0.90
- **IoU**: ~0.75-0.85  
- **Training Time**: 6-12 hours (GPU dependent)

## 📁 Project Structure
```
├── code/
│   ├── models/          # Model implementations
│   ├── run.py          # Main training script
│   └── ...
├── notebooks/          # Jupyter analysis notebooks
├── requirements.txt    # Dependencies
└── run.sh             # Training script
```

## 📄 License
MIT License - see LICENSE file for details.

## 🙏 Acknowledgments
- [Swin Transformer](https://arxiv.org/abs/2103.14030)
- [U-Net Architecture](https://arxiv.org/abs/1505.04597)
- Kaggle pneumothorax dataset contributors

---
**Note**: For research and educational purposes. Medical applications require proper validation.
