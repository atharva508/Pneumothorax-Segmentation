from PIL import Image
from glob import glob
import numpy as np
import matplotlib.pyplot as plt
from consts import *
import re
import os
import torch
from tqdm import tqdm
from datetime import datetime
from subprocess import Popen
from sklearn.metrics import f1_score
import torch.nn.functional as F

def load_all_from_path(path: str):
    # loads all HxW .pngs contained in path as a 4D np.array of shape (n_images, H, W, 3)
    # images are loaded as floats with values in the interval [0., 1.]
    return (
        np.stack(
            [
                np.array(Image.open(f))
                for f in tqdm(sorted(glob(path + "/*.png")), desc="Loading images")
            ]
        ).astype(np.float32)
        / 255.0
    )


def display_gpu_usage():
    try:
        used, available = torch.cuda.mem_get_info()
        log(
            f"GPU memory used: {used / 1024 / 1024:.2f} MB\tGPU memory available: {available / 1024 / 1024:.2f} MB"
        )

    except Exception as e:
        log(f"Error when getting GPU info: {e}")


def show_first_n(imgs, masks, n=5):
    # visualizes the first n elements of a series of images and segmentation masks
    imgs_to_draw = min(n, len(imgs))
    fig, axs = plt.subplots(2, imgs_to_draw, figsize=(18.5, 6))
    for i in range(imgs_to_draw):
        axs[0, i].imshow(imgs[i])
        axs[1, i].imshow(masks[i])
        axs[0, i].set_title(f"Image {i}")
        axs[1, i].set_title(f"Mask {i}")
        axs[0, i].set_axis_off()
        axs[1, i].set_axis_off()
    plt.show()


def image_to_patches(images, masks=None):
    # takes in a 4D np.array containing images and (optionally) a 4D np.array containing the segmentation masks
    # returns a 4D np.array with an ordered sequence of patches extracted from the image and (optionally) a np.array containing labels
    n_images = images.shape[0]  # number of images
    h, w = images.shape[1:3]  # shape of images
    # make sure images can be patched exactly
    assert (h % PATCH_SIZE) + (w % PATCH_SIZE) == 0

    images = images[:, :, :, :3]

    h_patches = h // PATCH_SIZE
    w_patches = w // PATCH_SIZE

    patches = images.reshape(
        (n_images, h_patches, PATCH_SIZE, w_patches, PATCH_SIZE, -1)
    )
    patches = np.moveaxis(patches, 2, 3)
    patches = patches.reshape(-1, PATCH_SIZE, PATCH_SIZE, 3)
    if masks is None:
        return patches

    masks = masks.reshape((n_images, h_patches, PATCH_SIZE, w_patches, PATCH_SIZE, -1))
    masks = np.moveaxis(masks, 2, 3)
    labels = np.mean(masks, (-1, -2, -3)) > CUTOFF  # compute labels
    labels = labels.reshape(-1).astype(np.float32)
    return patches, labels


def log(message: str, print_message=True):
    if print_message:
        print(message)
    # If OS is not Windows
    if not os.name == "nt" and False:
        t = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        to_write = f"[{t}]\t{message}"
        command = (
            f'TAG=$(git rev-parse --short HEAD);echo "{to_write}" >> logs/$TAG.log'
        )
        Popen(command, shell=True).wait()


def show_patched_image(patches, labels, h_patches=25, w_patches=25):
    # reorders a set of patches in their original 2D shape and visualizes them
    fig, axs = plt.subplots(h_patches, w_patches, figsize=(18.5, 18.5))
    for i, (p, l) in enumerate(zip(patches, labels)):
        # the np.maximum operation paints patches labeled as road red
        axs[i // w_patches, i % w_patches].imshow(
            np.maximum(p, np.array([l.item(), 0.0, 0.0]))
        )
        axs[i // w_patches, i % w_patches].set_axis_off()
    plt.show()


def accuracy_fn(y_hat, y):
    # computes classification accuracy
    return (y_hat.round() == y.round()).float().mean()


def create_submission(labels, test_filenames, submission_filename):
    os.makedirs(os.path.dirname(submission_filename), exist_ok=True)
    with open(submission_filename, "w") as f:
        f.write("id,prediction\n")
        for fn, patch_array in zip(sorted(test_filenames), labels):
            img_number = int(re.search(r"\d+", fn).group(0))
            for i in range(patch_array.shape[0]):
                for j in range(patch_array.shape[1]):
                    f.write(
                        "{:03d}_{}_{},{}\n".format(
                            img_number,
                            j * PATCH_SIZE,
                            i * PATCH_SIZE,
                            int(patch_array[i, j]),
                        )
                    )


def extract_features(x):
    return np.concatenate([np.mean(x, (-2, -3)), np.var(x, (-2, -3))], axis=1)


def load_data(train_path, val_path):
    train_images = load_all_from_path(os.path.join(train_path, "images"))
    train_masks = load_all_from_path(os.path.join(train_path, "groundtruth"))
    val_images = load_all_from_path(os.path.join(val_path, "images"))
    val_masks = load_all_from_path(os.path.join(val_path, "groundtruth"))

    return train_images, train_masks, val_images, val_masks


def np_to_tensor(x, device):
    # allocates tensors from np.arrays
    if device == "cpu":
        return torch.from_numpy(x).cpu()
    elif device == "mps":
        return torch.from_numpy(x).contiguous().to(torch.device("mps"))
    else:
        return (
            torch.from_numpy(x)
            .contiguous()
            .pin_memory()
            .to(device=device, non_blocking=True)
        )


def get_best_available_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def f1_score_fn(y_hat, y, threshold=CUTOFF):
    y_hat = torch.where(
        y_hat >= threshold, torch.ones_like(y_hat), torch.zeros_like(y_hat)
    )
    y = torch.where(y >= threshold, torch.ones_like(y), torch.zeros_like(y))

    return _f1_score_fn(y_hat, y)


def _f1_score_fn(y_hat, y):
    return f1_score(
        y_true=y.flatten().cpu().numpy(),
        y_pred=y_hat.flatten().cpu().numpy(),
    )


def dice_coefficient_fn(y_hat, y, threshold=CUTOFF, smooth=1e-6):
    """
    Calculate Dice coefficient for binary segmentation.
    
    Args:
        y_hat: Predicted segmentation masks (B, H, W) or (B, 1, H, W) - continuous values [0,1]
        y: Ground truth segmentation masks (B, H, W) or (B, 1, H, W) - binary values {0,1}
        threshold: Threshold for converting predictions to binary (default 0.5)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient as a torch tensor
    """
    # Ensure inputs are the same shape
    if len(y_hat.shape) == 4 and y_hat.shape[1] == 1:
        y_hat = y_hat.squeeze(1)  # Remove channel dimension if present
    if len(y.shape) == 4 and y.shape[1] == 1:
        y = y.squeeze(1)
    
    # CRITICAL FIX: Only threshold predictions, NOT ground truth
    y_hat_binary = (y_hat >= threshold).float()
    y_binary = y.float()  # Ground truth is already binary, just ensure float type
    
    # Flatten tensors for computation
    y_hat_flat = y_hat_binary.view(y_hat_binary.shape[0], -1)
    y_flat = y_binary.view(y_binary.shape[0], -1)
    
    # Calculate intersection and union
    intersection = (y_hat_flat * y_flat).sum(dim=1)
    total = y_hat_flat.sum(dim=1) + y_flat.sum(dim=1)
    
    # Calculate Dice coefficient
    dice = (2.0 * intersection + smooth) / (total + smooth)
    
    # Return mean dice across batch
    return dice.mean()


def dice_coefficient_percentage_fn(y_hat, y, threshold=CUTOFF, smooth=1e-6):
    """
    Calculate Dice coefficient as a percentage for binary segmentation.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        threshold: Threshold for converting predictions to binary (default 0.5)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient as a percentage (0-100)
    """
    dice = dice_coefficient_fn(y_hat, y, threshold, smooth)
    return dice * 100.0


def dice_multi_threshold_fn(y_hat, y, thresholds=None, smooth=1e-6):
    """
    Calculate Dice coefficient for multiple thresholds.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        thresholds: List of thresholds to evaluate (default: [0.1, 0.3, 0.5, 0.7, 0.9])
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dictionary mapping threshold to Dice coefficient
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    results = {}
    for threshold in thresholds:
        dice = dice_coefficient_fn(y_hat, y, threshold, smooth)
        results[threshold] = dice.item() if torch.is_tensor(dice) else dice
    
    return results


def analyze_threshold_performance(y_hat, y, thresholds=None, metrics=None, smooth=1e-6):
    """
    Comprehensive threshold analysis for multiple metrics.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        thresholds: List of thresholds to evaluate (default: [0.1, 0.2, ..., 0.9])
        metrics: List of metric functions to evaluate (default: ['dice', 'iou', 'sensitivity', 'specificity'])
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Dictionary with threshold analysis results
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    if metrics is None:
        metrics = ['dice', 'iou', 'sensitivity', 'specificity']
    
    # Map metric names to functions
    metric_fns = {
        'dice': dice_coefficient_fn,
        'iou': iou_fn,
        'sensitivity': sensitivity_fn,
        'specificity': specificity_fn
    }
    
    results = {}
    best_thresholds = {}
    
    # Calculate metrics for each threshold
    for metric_name in metrics:
        if metric_name not in metric_fns:
            continue
            
        metric_fn = metric_fns[metric_name]
        metric_results = {}
        
        for threshold in thresholds:
            try:
                score = metric_fn(y_hat, y, threshold, smooth)
                metric_results[threshold] = score.item() if torch.is_tensor(score) else score
            except Exception as e:
                print(f"Warning: Error computing {metric_name} at threshold {threshold}: {e}")
                metric_results[threshold] = 0.0
        
        results[metric_name] = metric_results
        
        # Find best threshold for this metric
        if metric_results:
            best_threshold = max(metric_results.items(), key=lambda x: x[1])
            best_thresholds[metric_name] = {
                'threshold': best_threshold[0],
                'score': best_threshold[1]
            }
    
    return {
        'results': results,
        'best_thresholds': best_thresholds,
        'thresholds': thresholds
    }


def print_threshold_analysis(analysis_results, title="Threshold Analysis"):
    """
    Pretty print threshold analysis results.
    
    Args:
        analysis_results: Results from analyze_threshold_performance
        title: Title for the analysis output
    """
    print(f"\n{'='*60}")
    print(f"{title:^60}")
    print(f"{'='*60}")
    
    results = analysis_results['results']
    best_thresholds = analysis_results['best_thresholds']
    thresholds = analysis_results['thresholds']
    
    # Print header
    header = f"{'Threshold':<12}"
    for metric in results.keys():
        header += f"{metric.upper():<12}"
    print(header)
    print("-" * len(header))
    
    # Print results for each threshold
    for threshold in thresholds:
        row = f"{threshold:<12.3f}"
        for metric, metric_results in results.items():
            score = metric_results.get(threshold, 0.0)
            row += f"{score:<12.4f}"
        print(row)
    
    # Print best thresholds
    print(f"\n{'Best Thresholds:':<15}")
    print("-" * 40)
    for metric, best_info in best_thresholds.items():
        print(f"{metric.upper():<15} {best_info['threshold']:.3f} (score: {best_info['score']:.4f})")
    
    print(f"{'='*60}\n")


def iou_fn(y_hat, y, threshold=CUTOFF, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) for binary segmentation.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        threshold: Threshold for converting predictions to binary (default 0.5)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        IoU as a torch tensor
    """
    # Ensure inputs are the same shape
    if len(y_hat.shape) == 4 and y_hat.shape[1] == 1:
        y_hat = y_hat.squeeze(1)
    if len(y.shape) == 4 and y.shape[1] == 1:
        y = y.squeeze(1)
    
    # CRITICAL FIX: Only threshold predictions, NOT ground truth
    y_hat_binary = (y_hat >= threshold).float()
    y_binary = y.float()  # Ground truth is already binary
    
    # Flatten tensors for computation
    y_hat_flat = y_hat_binary.view(y_hat_binary.shape[0], -1)
    y_flat = y_binary.view(y_binary.shape[0], -1)
    
    # Calculate intersection and union
    intersection = (y_hat_flat * y_flat).sum(dim=1)
    union = y_hat_flat.sum(dim=1) + y_flat.sum(dim=1) - intersection
    
    # Handle edge case: if both prediction and ground truth are empty
    # Set IoU to 1.0 (perfect score) instead of relying on smoothing
    both_empty = (union == 0)
    iou = (intersection + smooth) / (union + smooth)
    iou = torch.where(both_empty, torch.ones_like(iou), iou)
    
    # Return mean IoU across batch
    return iou.mean()


def sensitivity_fn(y_hat, y, threshold=CUTOFF, smooth=1e-6):
    """
    Calculate Sensitivity (Recall/True Positive Rate) for binary segmentation.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        threshold: Threshold for converting predictions to binary (default 0.5)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Sensitivity as a torch tensor
    """
    # Ensure inputs are the same shape
    if len(y_hat.shape) == 4 and y_hat.shape[1] == 1:
        y_hat = y_hat.squeeze(1)
    if len(y.shape) == 4 and y.shape[1] == 1:
        y = y.squeeze(1)
    
    # CRITICAL FIX: Only threshold predictions, NOT ground truth
    y_hat_binary = (y_hat >= threshold).float()
    y_binary = y.float()  # Ground truth is already binary
    
    # Flatten tensors for computation
    y_hat_flat = y_hat_binary.view(y_hat_binary.shape[0], -1)
    y_flat = y_binary.view(y_binary.shape[0], -1)
    
    # Calculate True Positives and actual positives
    true_positives = (y_hat_flat * y_flat).sum(dim=1)
    actual_positives = y_flat.sum(dim=1)
    
    # Handle edge case: if no positive pixels in ground truth
    # Set sensitivity to 1.0 if model also predicts no positives, 0.0 otherwise
    no_positives = (actual_positives == 0)
    model_no_positives = (y_hat_flat.sum(dim=1) == 0)
    perfect_on_negatives = no_positives & model_no_positives
    
    # Calculate Sensitivity with proper edge case handling
    sensitivity = (true_positives + smooth) / (actual_positives + smooth)
    sensitivity = torch.where(no_positives, 
                            torch.where(model_no_positives, torch.ones_like(sensitivity), torch.zeros_like(sensitivity)),
                            sensitivity)
    
    # Return mean sensitivity across batch
    return sensitivity.mean()


def specificity_fn(y_hat, y, threshold=CUTOFF, smooth=1e-6):
    """
    Calculate Specificity (True Negative Rate) for binary segmentation.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        threshold: Threshold for converting predictions to binary (default 0.5)
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Specificity as a torch tensor
    """
    # Ensure inputs are the same shape
    if len(y_hat.shape) == 4 and y_hat.shape[1] == 1:
        y_hat = y_hat.squeeze(1)
    if len(y.shape) == 4 and y.shape[1] == 1:
        y = y.squeeze(1)
    
    # CRITICAL FIX: Only threshold predictions, NOT ground truth
    y_hat_binary = (y_hat >= threshold).float()
    y_binary = y.float()  # Ground truth is already binary
    
    # Flatten tensors for computation
    y_hat_flat = y_hat_binary.view(y_hat_binary.shape[0], -1)
    y_flat = y_binary.view(y_binary.shape[0], -1)
    
    # Calculate True Negatives and actual negatives
    true_negatives = ((1 - y_hat_flat) * (1 - y_flat)).sum(dim=1)
    actual_negatives = (1 - y_flat).sum(dim=1)
    
    # Handle edge case: if no negative pixels in ground truth (all pixels are positive)
    # Set specificity to 1.0 if model also predicts all positives, 0.0 otherwise
    no_negatives = (actual_negatives == 0)
    model_all_positives = (y_hat_flat.sum(dim=1) == y_hat_flat.shape[1])
    perfect_on_positives = no_negatives & model_all_positives
    
    # Calculate Specificity with proper edge case handling
    specificity = (true_negatives + smooth) / (actual_negatives + smooth)
    specificity = torch.where(no_negatives,
                            torch.where(model_all_positives, torch.ones_like(specificity), torch.zeros_like(specificity)),
                            specificity)
    
    # Return mean specificity across batch
    return specificity.mean()


def patch_accuracy_fn(y_hat, y):
    w = y_hat.shape[-1]
    size = PATCH_SIZE if w > 250 else PATCH_SIZE // 2
    # computes accuracy weighted by patches (metric used on Kaggle for evaluation)
    h_patches = y.shape[-2] // size
    w_patches = y.shape[-1] // size
    patches_hat = (
        y_hat.reshape(-1, 1, h_patches, size, w_patches, size).mean((-1, -3)) > CUTOFF
    )
    patches = y.reshape(-1, 1, h_patches, size, w_patches, size).mean((-1, -3)) > CUTOFF
    return (patches == patches_hat).float().mean()


def patch_f1_score_fn(y_hat, y):
    w = y_hat.shape[-1]
    size = PATCH_SIZE if w > 250 else PATCH_SIZE // 2
    # computes accuracy weighted by patches (metric used on Kaggle for evaluation)
    h_patches = y.shape[-2] // size
    w_patches = y.shape[-1] // size
    patches_hat = (
        y_hat.reshape(-1, 1, h_patches, size, w_patches, size).mean((-1, -3)) > CUTOFF
    )
    patches = y.reshape(-1, 1, h_patches, size, w_patches, size).mean((-1, -3)) > CUTOFF

    return _f1_score_fn(y=patches, y_hat=patches_hat)


def crop_to_size(images, labels, size=208):
    # TODO this function is not at all modular
    print(images.shape, labels.shape)
    n, h, w, c = images.shape
    cropped_images = np.zeros((4 * n, size, size, c), dtype=images.dtype)
    cropped_labels = np.zeros((4 * n, size, size), dtype=labels.dtype)
    for i, (image, label) in enumerate(zip(images, labels)):
        cropped_images[i] = image[0:size, 0:size, :]
        cropped_labels[i] = label[0:size, 0:size]

        cropped_images[i + 1] = image[0:size, w - size :, :]
        cropped_labels[i + 1] = label[0:size, w - size :]

        cropped_images[i + 2] = image[h - size :, 0:size:, :]
        cropped_labels[i + 2] = label[h - size :, 0:size]

        cropped_images[i + 3] = image[h - size :, w - size :, :]
        cropped_labels[i + 3] = label[h - size :, w - size :]
    return cropped_images, cropped_labels


def crop_to_size_with_crop_index(image, label, index, size=208):
    _, h, w = image.shape

    if index == 0:
        cropped_image = image[:, 0:size, 0:size]
        cropped_label = label[:, 0:size, 0:size]

    elif index == 1:
        cropped_image = image[:, 0:size, w - size :]
        cropped_label = label[:, 0:size, w - size :]

    elif index == 2:
        cropped_image = image[:, h - size :, 0:size]
        cropped_label = label[:, h - size :, 0:size]

    elif index == 3:
        cropped_image = image[:, h - size :, w - size :]
        cropped_label = label[:, h - size :, w - size :]

    return cropped_image, cropped_label





def get_optimal_threshold(y_hat, y, metric='dice', thresholds=None, smooth=1e-6):
    """
    Find the optimal threshold for a given metric.
    
    Args:
        y_hat: Predicted segmentation masks - continuous values [0,1]
        y: Ground truth segmentation masks - binary values {0,1}
        metric: Metric to optimize ('dice', 'iou', 'sensitivity', 'specificity')
        thresholds: List of thresholds to test (default: [0.1, 0.2, ..., 0.9])
        smooth: Smoothing factor to avoid division by zero
        
    Returns:
        Tuple of (optimal_threshold, best_score)
    """
    if thresholds is None:
        thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    
    metric_fns = {
        'dice': dice_coefficient_fn,
        'iou': iou_fn,
        'sensitivity': sensitivity_fn,
        'specificity': specificity_fn
    }
    
    if metric not in metric_fns:
        raise ValueError(f"Unknown metric: {metric}. Available: {list(metric_fns.keys())}")
    
    metric_fn = metric_fns[metric]
    best_score = -1
    best_threshold = thresholds[0]
    
    for threshold in thresholds:
        try:
            score = metric_fn(y_hat, y, threshold, smooth)
            score_value = score.item() if torch.is_tensor(score) else score
            
            if score_value > best_score:
                best_score = score_value
                best_threshold = threshold
        except Exception as e:
            print(f"Warning: Error computing {metric} at threshold {threshold}: {e}")
            continue
    
    return best_threshold, best_score