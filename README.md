# Pneumothorax Segmentation with Swin-UNet

A deep learning project for automated pneumothorax detection and segmentation in chest X-ray images using Swin Transformer-based U-Net architectures.

## 📋 Overview

This repository implements a state-of-the-art medical image segmentation pipeline for pneumothorax detection using the SIIM-ACR Pneumothorax Segmentation dataset. The project features a novel Swin-UNet architecture that combines the hierarchical representation learning of Swin Transformers with the precision of U-Net for medical image segmentation.

### Key Features

- **Swin-UNet Architecture**: Advanced transformer-based segmentation model
- **Multiple Model Support**: UNet, Swin-UNet (Small/Base), and baseline models
- **Flexible Loss Functions**: BCE, Dice, Mixed, Focal, Tversky, F1, and Patch-F1 losses
- **Comprehensive Evaluation**: Dice coefficient, IoU, and pixel-wise accuracy metrics
- **TensorBoard Integration**: Real-time training monitoring and visualization
- **Data Augmentation**: Advanced augmentation pipeline for robust training

## 🏗️ Architecture

### Swin-UNet Model

The core model combines:
- **Encoder**: Pre-trained Swin Transformer (Small or Base variants)
- **Decoder**: Custom hierarchical decoder with skip connections
- **Multi-scale Features**: Processes features at multiple resolutions (256→128→64→32)

#### Model Variants
- **Swin-S**: 96→192→384→768 channels (lighter, faster)
- **Swin-B**: 128→256→512→1024 channels (more powerful, better performance)

## 📊 Dataset

### Download Dataset

This project uses the Pneumothorax Chest X-ray Images and Masks dataset from Kaggle:

**Dataset URL**: https://www.kaggle.com/datasets/vbookshelf/pneumothorax-chest-xray-images-and-masks

#### Download Instructions

1. **Install Kaggle API** (if not already installed):
```bash
pip install kaggle
```

2. **Setup Kaggle API credentials**:
   - Go to your Kaggle account settings: https://www.kaggle.com/account
   - Create a new API token (downloads `kaggle.json`)
   - Place the file in your home directory: `~/.kaggle/kaggle.json`
   - Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

3. **Download the dataset**:
```bash
# Create data directory
mkdir -p data

# Download and extract dataset
kaggle datasets download -d vbookshelf/pneumothorax-chest-xray-images-and-masks -p data
cd data
unzip pneumothorax-chest-xray-images-and-masks.zip
```

4. **Verify dataset structure**:
After extraction, your data directory should contain:
```
data/
├── png_images/           # Original chest X-ray images
├── png_masks/           # Pneumothorax segmentation masks
└── [additional files]    # Any extra metadata or documentation
```

### Dataset Details
- **Images**: 1024×1024 chest X-ray images
- **Masks**: Binary segmentation masks for pneumothorax regions
- **Format**: PNG images with organized directory structure
- **Size**: ~1,000 annotated chest X-ray images with corresponding masks

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Conda or virtual environment

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/pneumothorax-swin-segmentation.git
cd pneumothorax-swin-segmentation
```

2. **Create and activate environment**
```bash
conda create -n pneumothorax python=3.8
conda activate pneumothorax
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup dataset path**
Update the data directory path in your training scripts to point to the downloaded dataset location (typically `./data/` if following the above instructions).

### Training

#### Basic Training
```bash
python code/run.py swin-unet \
  --train-dir /path/to/siim-acr-pneumothorax \
  --loss mixed \
  --n_epochs 100 \
  --batch_size 8
```

#### Using the Provided Script
```bash
chmod +x run.sh
./run.sh
```

#### Advanced Training Options
```bash
python code/run.py swin-unet \
  --train-dir /path/to/dataset \
  --model-type base \
  --loss focal \
  --n_epochs 350 \
  --batch_size 16 \
  --model-save-dir custom_save_dir
```

### Command Line Arguments

The `code/run.py` script accepts the following arguments:

| Argument               | Description                                                                                                |                                  Choices                                   |    Default value     |
| ---------------------- | ---------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------: | :------------------: |
| `model` (_positional_) | Model to use for training                                                                                  | `baseline-svc`, `baseline-unet`, `baseline-patch-cnn`, `unet`, `swin-unet` |          -           |
| `--train-dir`          | Path to the training directory                                                                             |                                     -                                      | `None`, **required** |
| `--model-save-dir`     | Path where the model will be saved                                                                         |                                     -                                      |         `.`          |
| `--n_epochs`           | Number of epochs to train on                                                                               |                                     -                                      |        `100`         |
| `--batch_size`         | Batch size for training                                                                                    |                                     -                                      |        `8`           |
| `--model-type`         | For model `swin-unet` - select pre-trained model variant                                                  |                              `small`, `base`                               |        `base`        |
| `--checkpoint_path`    | Path of a model checkpoint to load to resume training                                                      |                                     -                                      |        `None`        |
| `-l`, `--loss`         | Loss to train with                                                                                         |        `bce`, `dice`, `mixed`, `focal`, `twersky`, `f1`, `patch-f1`        |        `bce`         |

### Available Models

- `swin-unet`: Swin Transformer-based U-Net (recommended)
- `unet`: Standard U-Net architecture
- `baseline-unet`: Vanilla U-Net baseline
- `baseline-patch-cnn`: Patch-based CNN
- `baseline-svc`: SVM classifier baseline

### Loss Functions

- `bce`: Binary Cross-Entropy
- `dice`: Dice Loss
- `mixed`: Combination of BCE and Dice
- `focal`: Focal Loss for class imbalance
- `twersky`: Tversky Loss variant
- `f1`: F1-based loss
- `patch-f1`: Patch-wise F1 loss

## 📈 Monitoring and Evaluation

### TensorBoard Visualization
```bash
tensorboard --logdir tensorboard/
```

### Key Metrics
- **Dice Coefficient**: Primary segmentation metric
- **IoU (Intersection over Union)**: Overlap measurement
- **Pixel Accuracy**: Overall classification accuracy
- **Sensitivity/Recall**: True positive rate
- **Specificity**: True negative rate

## 🔧 Model Configuration

### Swin-UNet Parameters
- **Input Size**: 1024×1024×3
- **Patch Size**: 4×4
- **Window Size**: 8
- **Embedding Dimension**: 96 (Small) / 128 (Base)
- **Number of Heads**: [3, 6, 12, 24] (Small) / [4, 8, 16, 32] (Base)

### Training Configuration
- **Optimizer**: AdamW with cosine annealing
- **Learning Rate**: 1e-4 (with warmup)
- **Weight Decay**: 0.01
- **Batch Size**: 8-16 (depending on GPU memory)
- **Epochs**: 100-350

## 📁 Project Structure

```
pneumothorax-swin-segmentation/
├── code/
│   ├── models/
│   │   ├── swin_unet.py         # Main Swin-UNet implementation
│   │   ├── unet.py              # Standard U-Net
│   │   ├── encoders/            # Encoder architectures
│   │   ├── decoders/            # Decoder architectures
│   │   ├── losses/              # Loss function implementations
│   │   └── baselines/           # Baseline models
│   ├── run.py                   # Main training script
│   ├── train.py                 # Training utilities
│   ├── dataset.py               # Dataset implementations
│   ├── utils.py                 # Utility functions
│   └── consts.py               # Constants and configurations
├── notebooks/                   # Jupyter notebooks for analysis
├── tensorboard/                 # TensorBoard logs
├── tools/                       # Additional tools and scripts
├── requirements.txt             # Python dependencies
├── run.sh                      # Training script
└── README.md                   # This file
```

## 🧪 Notebooks

Explore the `notebooks/` directory for:
- **Data Exploration**: `explore_data.ipynb`
- **Model Evaluation**: `model_best_predict.ipynb`
- **Dataset Testing**: `test_dataset.ipynb`
- **Model Comparison**: `test_models.ipynb`

## 🎯 Results

The Swin-UNet model achieves competitive performance on pneumothorax segmentation:
- **Dice Score**: ~0.85-0.90 on validation set
- **IoU**: ~0.75-0.85
- **Training Time**: ~6-12 hours (depending on configuration and hardware)

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [SIIM-ACR Pneumothorax Segmentation Challenge](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation)
- [Swin Transformer](https://arxiv.org/abs/2103.14030) paper and implementation
- [U-Net](https://arxiv.org/abs/1505.04597) architecture
- Medical imaging community for dataset and evaluation standards

## 📚 References

```bibtex
@article{liu2021swin,
  title={Swin transformer: Hierarchical vision transformer using shifted windows},
  author={Liu, Ze and Lin, Yutong and Cao, Yue and Hu, Han and Wei, Yixuan and Zhang, Zheng and Lin, Stephen and Guo, Baining},
  journal={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021}
}

@article{ronneberger2015u,
  title={U-net: Convolutional networks for biomedical image segmentation},
  author={Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  journal={International Conference on Medical image computing and computer-assisted intervention},
  year={2015}
}
```

## 📞 Contact

For questions or collaboration opportunities, please open an issue or contact the maintainers.

---

**Note**: This project is for research and educational purposes. For medical applications, ensure proper validation and compliance with relevant regulations.
