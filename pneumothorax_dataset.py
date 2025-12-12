"""
Simplified SIIM-ACR Pneumothorax Segmentation Dataset and DataLoader

This is a simplified version that doesn't require pandas and works with basic Python libraries.
It creates a dataset and dataloader for pneumothorax chest X-ray segmentation.

Dataset structure:
- Images: PNG files in png_images/ directory  
- Masks: PNG files in png_masks/ directory
- Naming convention: {number}_{train/test}_{0/1}_.png
  where the last digit indicates pneumothorax presence (0=no, 1=yes)
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from typing import Tuple, Optional, Callable
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SimplePneumothoraxDataset(Dataset):
    """
    Simplified PyTorch Dataset for SIIM-ACR Pneumothorax Segmentation.
    
    This dataset loads chest X-ray images and their corresponding pneumothorax
    segmentation masks for training segmentation models.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        image_size: Tuple[int, int] = (512, 512),
        max_samples: Optional[int] = None
    ):
        """
        Initialize the SimplePneumothoraxDataset.
        
        Args:
            data_dir: Path to dataset directory containing png_images and png_masks
            split: Dataset split - 'train', 'test', or 'all'
            transform: Optional transform to be applied to images
            target_transform: Optional transform to be applied to masks
            image_size: Target size for resizing images and masks
            max_samples: Maximum number of samples to load (for testing)
        """
        self.data_dir = data_dir
        self.split = split.lower()
        self.transform = transform
        self.target_transform = target_transform
        self.image_size = image_size
        self.max_samples = max_samples
        
        # Set up paths
        self.images_dir = os.path.join(data_dir, 'png_images')
        self.masks_dir = os.path.join(data_dir, 'png_masks')
        
        # Verify directories exist
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not os.path.exists(self.masks_dir):
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")
        
        # Get file list based on split
        self._prepare_file_list()
        
        print(f"Loaded {len(self.file_list)} samples for {self.split} split")
        
        # Calculate statistics
        pneumo_count = sum(1 for _, has_pneumo in self.file_list if has_pneumo)
        normal_count = len(self.file_list) - pneumo_count
        print(f"Pneumothorax cases: {pneumo_count}")
        print(f"Normal cases: {normal_count}")
    
    def _prepare_file_list(self):
        """Prepare the list of files based on the requested split."""
        self.file_list = []
        
        # Get all image files
        image_files = [f for f in os.listdir(self.images_dir) if f.endswith('.png')]
        
        for filename in image_files:
            # Parse filename: {number}_{train/test}_{0/1}_.png
            try:
                base_name = filename.replace('.png', '')
                parts = base_name.split('_')
                
                if len(parts) >= 3:
                    file_id = parts[0]
                    file_split = parts[1]
                    has_pneumo = int(parts[2]) == 1
                    
                    # Filter by split
                    if self.split == 'all' or file_split == self.split:
                        # Check if corresponding mask exists
                        mask_path = os.path.join(self.masks_dir, filename)
                        if os.path.exists(mask_path):
                            self.file_list.append((filename, has_pneumo))
                        else:
                            print(f"Warning: Mask not found for {filename}")
                            
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse filename {filename}: {e}")
                continue
        
        # Limit samples if requested
        if self.max_samples and len(self.file_list) > self.max_samples:
            self.file_list = self.file_list[:self.max_samples]
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.file_list)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image, mask) where:
            - image: torch.Tensor of shape (C, H, W)
            - mask: torch.Tensor of shape (1, H, W) with binary values (to match model output)
        """
        filename, has_pneumo = self.file_list[idx]
        
        # Load image and mask
        img_path = os.path.join(self.images_dir, filename)
        mask_path = os.path.join(self.masks_dir, filename)
        
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Load mask
            mask = Image.open(mask_path).convert('L')  # Grayscale
            
            # Resize to target size
            image = image.resize(self.image_size, Image.Resampling.LANCZOS)
            mask = mask.resize(self.image_size, Image.Resampling.NEAREST)
            
            # Convert mask to binary (0 or 1) BEFORE applying transforms
            mask_array = np.array(mask)
            mask_binary = (mask_array > 128).astype(np.uint8)  # Convert to binary 0/1
            
            # Apply transforms
            if self.transform:
                aug = self.transform(image=np.array(image), mask=mask_binary)
                image = aug["image"]   # CxHxW, float32 normalized
                mask = aug["mask"]    # HxW, should preserve binary values {0,1}
                
                # CRITICAL FIX: Ensure mask remains binary after transforms
                if isinstance(mask, torch.Tensor):
                    # Check for ToTensorV2 normalization issue (values like 0.00392 = 1/255)
                    unique_vals = torch.unique(mask)
                    has_fractional = torch.any((unique_vals > 0) & (unique_vals < 0.5))
                    
                    if has_fractional:
                        print(f"🔧 FIXING NORMALIZED MASK: Converting {unique_vals} to binary")
                        # Convert 0.00392 → 1.0, keep 0.0 → 0.0
                        mask = (mask > 0.001).float()
                    else:
                        # Ensure mask is float32 for training
                        mask = mask.float()
                else:
                    # Handle numpy array case
                    unique_vals = np.unique(mask)
                    has_fractional = np.any((unique_vals > 0) & (unique_vals < 0.5))
                    
                    if has_fractional:
                        print(f"🔧 FIXING NORMALIZED NUMPY MASK: Converting {unique_vals} to binary")
                        mask = (mask > 0.001).astype(np.float32)
                    else:
                        mask = mask.astype(np.float32)
                    mask = torch.from_numpy(mask)
                    
                # ADD CHANNEL DIMENSION: Convert [H, W] -> [1, H, W] to match model output
                print(f"🔍 Before unsqueeze: mask.shape = {mask.shape}")
                if len(mask.shape) == 2:  # [H, W]
                    mask = mask.unsqueeze(0)  # -> [1, H, W]
                    print(f"🔍 After unsqueeze: mask.shape = {mask.shape}")
                else:
                    print(f"🔍 Mask already has {len(mask.shape)} dimensions, not unsqueezing")
            else:
                # throw an exception if no transform is provided
                raise ValueError("Transform function must be provided for image and mask preprocessing.")
            
            return image, mask
            
        except (FileNotFoundError, IOError, OSError) as e:
            print(f"Error loading sample {idx} ({filename}): {e}")
            # Return a dummy sample in case of file I/O error
            dummy_image = torch.zeros(3, *self.image_size)
            dummy_mask = torch.zeros(1, *self.image_size)  # [1, H, W] to match model output
            return dummy_image, dummy_mask
        except Exception as e:
            print(f"Unexpected error loading sample {idx} ({filename}): {e}")
            # Re-raise unexpected errors for debugging
            raise
    
    def get_class_distribution(self):
        """Get the distribution of classes in the dataset."""
        pneumo_count = sum(1 for _, has_pneumo in self.file_list if has_pneumo)
        normal_count = len(self.file_list) - pneumo_count
        
        return {
            'normal': normal_count,
            'pneumothorax': pneumo_count,
            'total': len(self.file_list)
        }

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

def get_swin_transforms_albu(image_size=(224, 224), training=True, mask_float=True, grayscale_medical=True):
    """
    Albumentations pipeline for Swin (image + binary mask).

    Args:
        image_size: (W, H) multiple of 32 (e.g., 224, 384, 512).
        training: True => augment; False => eval.
        mask_float: cast mask to float {0,1} for BCEWithLogitsLoss/Dice/BCE+Dice.
        grayscale_medical: if True, auto expand 1ch → 3ch and avoid hue/saturation shifts.
    """

    # --- helpers ---
    # Ensure RGB 3ch (Swin/torchvision weights expect RGB). If your loader already returns RGB,
    # this is a no-op for 3-channel inputs.
    def _to_rgb(img, **kwargs):  # Accept additional kwargs to handle Albumentations 2.0
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.shape[2] == 1:
            return np.repeat(img, 3, axis=2)
        # Convert BGR (common from cv2 loaders) → RGB
        # Comment out if your loader already provides RGB.
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # After geometric transforms, re-binarize to kill soft edges from warps
    def _binarize_mask(m, **kwargs):  # Accept additional kwargs to handle Albumentations 2.0
        if m.dtype != np.float32:
            m = m.astype(np.float32)
        return (m > 0.5).astype(np.float32) if mask_float else (m > 0.5).astype(m.dtype)

    normalize = A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225))

    to_tensor = ToTensorV2(
        transpose_mask=False              # mask: HxW → HxW (no C dim initially)
    )

    # Always finish at exact model size
    resize_final = A.Resize(height=image_size[1], width=image_size[0],
                            interpolation=cv2.INTER_LINEAR)

    # --- shared base ---
    base = [
        A.Lambda(image=_to_rgb) if grayscale_medical else A.NoOp(),
    ]

    if training:
        aug = [
            # Random crop+scale that preserves final size (nice for Swin)
            A.RandomResizedCrop(
                size=(image_size[1], image_size[0]),  # (height, width) for v2.0
                scale=(0.8, 1.0), ratio=(0.9, 1.1),
                interpolation=cv2.INTER_LINEAR, p=1.0
            ),

            # Gentle flips (vertical low prob for medical CXRs)
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),

            # Small affine jitter; Albumentations uses nearest for masks internally
            A.Affine(
                translate_percent=0.05, scale=0.05, rotate=10,
                interpolation=cv2.INTER_LINEAR,
                p=0.6
            ),

            # Very light elastic/grid to avoid unrealistic anatomy distortions
            A.GridDistortion(num_steps=4, distort_limit=0.03, p=0.2),
            A.ElasticTransform(alpha=10, sigma=1.0,
                               interpolation=cv2.INTER_LINEAR,
                               p=0.1),

            # Illumination/contrast (avoid hue shifts for grayscale content)
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.15),  # Correct parameter for v2.0
            A.MotionBlur(blur_limit=3, p=0.05),

            # Simulate occlusions; keep small so as not to erase tiny lesions
            A.CoarseDropout(num_holes_range=(1, 4), 
                            hole_height_range=(0.05, 0.1), 
                            hole_width_range=(0.05, 0.1),
                            fill=0, p=0.1),  # Correct parameters for v2.0

            # Safety: sometimes RandomResizedCrop returns size already; this keeps pipeline robust
            resize_final,

            # Normalize + cast
            A.Lambda(mask=_binarize_mask),
            normalize,
            to_tensor,
        ]
        tfm = A.Compose(base + aug)
    else:
        tfm = A.Compose(base + [
            A.LongestMaxSize(max_size=max(image_size), interpolation=cv2.INTER_LINEAR),
            A.PadIfNeeded(min_height=image_size[1], min_width=image_size[0],
                          border_mode=cv2.BORDER_REFLECT_101),
            resize_final,
            A.Lambda(mask=_binarize_mask),
            normalize,
            to_tensor,
        ])

    return tfm


def create_swin_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    image_size: Tuple[int, int] = (384, 384),
    num_workers: int = 16,
    train_split_ratio: float = 0.9,
    random_seed: int = 42,
    max_samples: Optional[int] = None,
    include_test: bool = False
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create train, validation, and optionally test dataloaders optimized for Swin Transformer.
    
    Args:
        data_dir: Path to dataset directory
        batch_size: Batch size for dataloaders
        image_size: Target image size (recommended: 224x224, 384x384, or 512x512 for Swin)
        num_workers: Number of worker processes for data loading
        train_split_ratio: Ratio of data to use for training
        random_seed: Random seed for reproducible splits
        max_samples: Maximum samples to load (for testing)
        include_test: Whether to include test dataloader
        
    Returns:
        Tuple of (train_dataloader, val_dataloader, test_dataloader)
        test_dataloader is None if include_test=False
    """
    
    # Validate image size for Swin Transformer
    h, w = image_size
    if h % 32 != 0 or w % 32 != 0:
        print(f"Warning: Image size {image_size} is not divisible by 32.")
        print(f"Swin Transformer works best with sizes divisible by 32 (e.g., 224, 256, 384, 512)")
    
    # Get Swin-optimized transforms first
    train_transform = get_swin_transforms_albu(
        image_size=image_size, training=True
    )
    val_transform = get_swin_transforms_albu(
        image_size=image_size, training=False
    )
    
    # Create dataset for the training split to get file list and split indices
    full_dataset = SimplePneumothoraxDataset(
        data_dir=data_dir,
        split='train',
        transform=val_transform,  # Use simple transform for file list creation
        target_transform=None,
        image_size=image_size,
        max_samples=max_samples
    )
    
    if len(full_dataset) == 0:
        raise ValueError("No training samples found in dataset")
    
    # Split into train and validation
    torch.manual_seed(random_seed)
    total_size = len(full_dataset)
    train_size = int(train_split_ratio * total_size)
    val_size = total_size - train_size
    
    train_indices, val_indices = torch.utils.data.random_split(
        range(total_size), [train_size, val_size]
    )
    
    # Create separate datasets with different transforms
    train_dataset = SimplePneumothoraxDataset(
        data_dir=data_dir,
        split='train',
        transform=train_transform,
        target_transform=None,  # Fixed: Add missing parameter
        image_size=image_size,
        max_samples=max_samples
    )
    
    val_dataset = SimplePneumothoraxDataset(
        data_dir=data_dir,
        split='train',
        transform=val_transform,
        target_transform=None,  # Fixed: Add missing parameter
        image_size=image_size,
        max_samples=max_samples
    )
    
    # Create subset datasets
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset, val_indices)
    
    # Create dataloaders with Swin-optimized settings
    train_dataloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,  # Important for Swin training stability
        persistent_workers=num_workers > 0,  # Improve performance
        prefetch_factor=2 if num_workers > 0 else None  # Prefetch batches
    )
    
    val_dataloader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    # Create test dataloader if requested
    test_dataloader = None
    if include_test:
        test_dataset = SimplePneumothoraxDataset(
            data_dir=data_dir,
            split='test',
            transform=val_transform,  # Use validation transforms (no augmentation)
            image_size=image_size,
            max_samples=max_samples
        )
        
        if len(test_dataset) > 0:
            test_dataloader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
                persistent_workers=num_workers > 0,
                prefetch_factor=2 if num_workers > 0 else None
            )
            print(f"  Test samples: {len(test_dataset)}")
        else:
            print("  No test samples found")
    
    print(f"Created Swin-optimized dataloaders:")
    print(f"  Training samples: {len(train_subset)}")
    print(f"  Validation samples: {len(val_subset)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {image_size} (Swin-compatible: {h % 32 == 0 and w % 32 == 0})")
    
    return train_dataloader, val_dataloader, test_dataloader


if __name__ == "__main__":
    # Test the Swin Transformer optimized dataset and dataloader
    print("Testing Pneumothorax Dataset and DataLoader")
    print("=" * 50)

    DATA_DIR = "../../../siim-acr-pneumothorax"
    IMAGE_SIZE = (224, 224)  # Swin-compatible size
    
    try:
        # Get transforms first
        train_transform = get_swin_transforms_albu(
            image_size=IMAGE_SIZE, training=True
        )
        
        # Test dataset creation
        print("1. Creating dataset...")
        dataset = SimplePneumothoraxDataset(
            data_dir=DATA_DIR,
            split='train',
            image_size=IMAGE_SIZE,
            transform=train_transform,  # Pass the transform here
            max_samples=50  # Small sample for testing
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        print(f"  Class distribution: {dataset.get_class_distribution()}")
        
        # Test sample loading
        if len(dataset) > 0:
            print("\n2. Testing sample loading...")
            image, mask = dataset[0]
            print(f"✓ Sample loaded successfully")
            print(f"  Image shape: {image.shape}")
            print(f"  Mask shape: {mask.shape}")
        
        # Test dataloader creation
        print("\n3. Creating dataloaders (including test)...")
        train_loader, val_loader, test_loader = create_swin_dataloaders(
            data_dir=DATA_DIR,
            batch_size=4,
            image_size=IMAGE_SIZE,
            num_workers=0,
            max_samples=20,
            include_test=True
        )
        
        print("✓ Dataloaders created successfully")
        
        # Test batch loading
        print("\n4. Testing batch loading...")
        
        # Test training loader
        for batch_idx, (images, masks) in enumerate(train_loader):
            print(f"✓ Train Batch {batch_idx + 1}: Images {images.shape}, Masks {masks.shape}")
            if batch_idx >= 1:  # Test only 2 batches
                break
        
        # Test validation loader
        for batch_idx, (images, masks) in enumerate(val_loader):
            print(f"✓ Val Batch {batch_idx + 1}: Images {images.shape}, Masks {masks.shape}")
            break  # Test only 1 batch
        
        # Test test loader if it exists
        if test_loader is not None:
            for batch_idx, (images, masks) in enumerate(test_loader):
                print(f"✓ Test Batch {batch_idx + 1}: Images {images.shape}, Masks {masks.shape}")
                break  # Test only 1 batch
        else:
            print("✓ No test data available")
        
        print("\n✓ All tests passed! Dataset and dataloaders are ready for training.")
        
    except FileNotFoundError:
        print("✗ Dataset directory not found. Please update DATA_DIR.")
    except Exception as e:
        print(f"✗ Error: {e}")