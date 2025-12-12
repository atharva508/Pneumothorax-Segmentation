from datetime import datetime
from pyexpat import model
from matplotlib.style import available
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from glob import glob as glob_search
from utils import *
from subprocess import Popen

pjoin = os.path.join
THRESH = 0.6

def manage_model_checkpoints(checkpoint_dir: str, max_models: int = 5):
    """
    Manage model checkpoints by keeping only the most recent max_models.
    
    Args:
        checkpoint_dir: Directory containing model checkpoints
        max_models: Maximum number of models to keep (default: 5)
    """
    if not os.path.exists(checkpoint_dir):
        return
    
    # Get all checkpoint files
    checkpoint_pattern = os.path.join(checkpoint_dir, "best_*.pt")
    checkpoint_files = glob_search(checkpoint_pattern)
    
    if len(checkpoint_files) <= max_models:
        return
    
    # Sort by modification time (oldest first)
    checkpoint_files.sort(key=os.path.getmtime)
    
    # Remove oldest files to keep only max_models
    if max_models == 0:
        files_to_remove = checkpoint_files  # Remove all files
    else:
        files_to_remove = checkpoint_files[:-max_models]
    
    for file_path in files_to_remove:
        try:
            os.remove(file_path)
            print(f"Removed old checkpoint: {os.path.basename(file_path)}")
        except OSError as e:
            print(f"Error removing {file_path}: {e}")


def show_val_samples(
    x, y, y_hat, model_save_path: str, model_name: str, train: bool = False
):
    # training callback to show predictions on validation set
    imgs_to_draw = min(5, len(x))
    if x.shape[-2:] == y.shape[-2:]:  # segmentation
        fig, axs = plt.subplots(5, imgs_to_draw, figsize=(18.5, 20))
        for i in range(imgs_to_draw):
            # Original image
            img = np.moveaxis(x[i], 0, -1)
            # Handle normalized images
            if img.min() < 0:  # ImageNet normalized
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = img * std + mean
            img = np.clip(img, 0, 1)
            axs[0, i].imshow(img)
            
            # Predicted mask (convert logits to probabilities if needed)
            pred_mask = y_hat[i].squeeze() if len(y_hat[i].shape) > 2 else y_hat[i]
            if len(pred_mask.shape) > 2:
                pred_mask = pred_mask[0] if pred_mask.shape[0] == 1 else pred_mask.mean(axis=0)
            
            
            # Show continuous predicted mask
            axs[1, i].imshow(pred_mask, cmap='gray', vmin=0, vmax=1)
            
            # Create binary predicted mask (thresholded at 0.5)
            pred_mask_binary = (pred_mask > THRESH).astype(float)
            axs[2, i].imshow(pred_mask_binary, cmap='gray', vmin=0, vmax=1)
            
            # True mask
            true_mask = y[i].squeeze() if len(y[i].shape) > 2 else y[i]
            if len(true_mask.shape) > 2:
                true_mask = true_mask[0] if true_mask.shape[0] == 1 else true_mask.mean(axis=0)
            
            # Debug: Check if true_mask has 0.00392 values in visualization
            unique_vals = np.unique(true_mask)
            if len(unique_vals) > 2 or np.any((unique_vals > 0) & (unique_vals < THRESH)):
                print(f"🔍 VISUALIZATION DEBUG Sample {i}: True mask has suspicious values: {unique_vals}")
                print(f"   This might be the source of 0.00392 in graph titles!")
            
            axs[3, i].imshow(true_mask, cmap='gray', vmin=0, vmax=1)
            
            # Overlay: True mask (red) vs Binary Predicted mask (green) vs Overlap (yellow)
            # Use binary predicted mask for comparison (this is what metrics actually evaluate)
            overlay = np.zeros((*true_mask.shape, 3))
            # True positives (overlap) - yellow
            overlap = (true_mask > THRESH) & (pred_mask_binary > THRESH)
            overlay[overlap] = [1, 1, 0]  # Yellow
            # False positives (predicted but not true) - green
            false_pos = (true_mask <= THRESH) & (pred_mask_binary > THRESH)
            overlay[false_pos] = [0, 1, 0]  # Green
            # False negatives (true but not predicted) - red
            false_neg = (true_mask > THRESH) & (pred_mask_binary <= THRESH)
            overlay[false_neg] = [1, 0, 0]  # Red
            
            axs[4, i].imshow(overlay)
            
            # Titles with diagnostic info
            axs[0, i].set_title(f"Original {i}")
            axs[1, i].set_title(f"Predicted (Continuous) {i}\nRange: [{pred_mask.min():.3f}, {pred_mask.max():.3f}]")
            
            # Count pixels above threshold for binary mask title
            pixels_above_thresh = np.sum(pred_mask_binary > THRESH)
            total_pixels = pred_mask_binary.size
            thresh_percent = (pixels_above_thresh / total_pixels) * 100
            axs[2, i].set_title(f"Predicted (Binary) {i}\n>{THRESH}: {pixels_above_thresh}/{total_pixels} ({thresh_percent:.1f}%)")
            
            axs[3, i].set_title(f"True Mask {i}\nUnique: {np.unique(true_mask)}")
            
            # Calculate overlap metrics for overlay title using binary predictions
            true_pos = np.sum(overlap)
            false_pos_count = np.sum(false_pos)
            false_neg_count = np.sum(false_neg)
            iou = true_pos / (true_pos + false_pos_count + false_neg_count) if (true_pos + false_pos_count + false_neg_count) > 0 else 0
            
            # Calculate additional metrics
            dice = (2 * true_pos) / (2 * true_pos + false_pos_count + false_neg_count) if (2 * true_pos + false_pos_count + false_neg_count) > 0 else 0
            sensitivity = true_pos / (true_pos + false_neg_count) if (true_pos + false_neg_count) > 0 else 0
            
            axs[4, i].set_title(f"Binary Comparison {i}\nIoU: {iou:.3f}, Dice: {dice:.3f}, Sens: {sensitivity:.3f}")
            
            for j in range(5):
                axs[j, i].set_axis_off()
    else:  # classification
        fig, axs = plt.subplots(1, imgs_to_draw, figsize=(18.5, 6))
        for i in range(imgs_to_draw):
            axs[i].imshow(np.moveaxis(x[i], 0, -1))
            axs[i].set_title(
                f"True: {np.round(y[i]).item()}; Predicted: {np.round(y_hat[i]).item()}"
            )
            axs[i].set_axis_off()
    path = pjoin(
        model_save_path,
        "images",
        model_name,
        f"{'train' if train else 'val'}_samples_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png",
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path)
    plt.close()


def train(
    train_dataloader,
    eval_dataloader,
    test_dataloader,
    model,
    loss_fn,
    metric_fns,
    best_metric_fn,
    optimizer,
    n_epochs,
    model_name,
    scheduler=None,
    save_state=True,
    checkpoint_path=None,
    model_save_path=None,
    interactive=True,
    max_saved_models=5,
):
    """
    Returns the path to the best model
    
    Args:
        max_saved_models: Maximum number of model checkpoints to keep (default: 5)
    """
    # Determine device from model parameters
    device = next(model.parameters()).device
    now = datetime.now()
    t = now.strftime("%Y-%m-%d_%H-%M-%S")
    # training loop
    logdir = "./tensorboard/net"
    writer = SummaryWriter(logdir)  # tensorboard writer (can also log images)

    history = {}  # collects metrics at the end of each epoch

    best_metric_fn_val = 0.0
    checkpoint_epoch = 0
    best_model_path = None  # Initialize to track saved model path
    
    # Track best validation Dice across all epochs
    best_val_dice_overall = 0.0
    best_val_dice_epoch = 0
    best_val_dice_threshold = 0.5
    corresponding_test_dice = 0.0
    corresponding_test_threshold = 0.5

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_metric_fn = checkpoint["best_metric_fn"]
        best_metric_fn_val = checkpoint["best_metric_fn_val"]
        checkpoint_epoch = checkpoint["epoch"]
        
        # Load best validation Dice tracking if available
        best_val_dice_overall = checkpoint.get("best_val_dice_overall", 0.0)
        best_val_dice_epoch = checkpoint.get("best_val_dice_epoch", 0)
        best_val_dice_threshold = checkpoint.get("best_val_dice_threshold", 0.5)
        corresponding_test_dice = checkpoint.get("corresponding_test_dice", 0.0)
        corresponding_test_threshold = checkpoint.get("corresponding_test_threshold", 0.5)
        
        log(
            f"""
            Model loaded:
            - epoch: {checkpoint_epoch}
            - Best metric function: {list(best_metric_fn.keys())[0]}
            - Current best metric function value: {best_metric_fn_val:.4f}
            - Best val Dice overall: {best_val_dice_overall:.4f} (epoch {best_val_dice_epoch})
        """
        )

    for epoch in range(
        checkpoint_epoch, n_epochs
    ):  # loop over the dataset multiple times

        # Add real-time logs
        log(f"Epoch {epoch + 1}/{n_epochs}", print_message=False)

        display_gpu_usage()

        # initialize metric list
        metrics = {"loss": [], "val_loss": [],"test_loss":[]}
        for k, _ in metric_fns.items():
            metrics[k] = []
            metrics["val_" + k] = []
        for k, _ in best_metric_fn.items():
            metrics[k] = []
            metrics["val_" + k] = []
        for k, _ in metric_fns.items():
            metrics[k] = []
            metrics["test_" + k] = []
        for k, _ in best_metric_fn.items():
            metrics[k] = []
            metrics["test_" + k] = []

        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{n_epochs}")
        # training
        model.train()
        for (x, y) in pbar:
            # Move tensors to the same device as model
            x = x.to(device)
            y = y.to(device)
            
            # CRITICAL FIX: Convert 0.00392 values to proper binary in training loop
            if torch.any((y > 0) & (y < 0.5)):
                #print(f"🔧 TRAINING LOOP FIX: Converting masks with 0.00392 values to binary")
                y = (y > 0.001).float()
            
            optimizer.zero_grad()  # zero out gradients
            y_hat = model(x)  # forward pass
            #print(y_hat.shape)
            loss = loss_fn(y_hat, y)
            loss.backward()  # backward pass
            
            # Add gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()  # optimize weights

            # log partial metrics
            metrics["loss"].append(loss.item())
            
            # Debug mask values every 10 batches to check for 0.00392 issue
            # if len(metrics["loss"]) % 10 == 0:
            #     print(f"\n🔍 BATCH {len(metrics['loss'])} DEBUG:")
            #     print(f"  Ground truth mask (y): unique values = {torch.unique(y)}")
            #     print(f"  Ground truth mask range: [{y.min():.6f}, {y.max():.6f}]")
            #     if torch.any((y > 0) & (y < 0.5)):
            #         print(f"  ⚠️  WARNING: Found mask values between 0 and 0.5 (like 0.00392)!")
            #         print(f"  This suggests ToTensorV2 normalization issue")
            #     else:
            #         print(f"  ✅ Mask values look correct")
                
            #     print(f"  Predictions (y_hat): range [{y_hat.min():.6f}, {y_hat.max():.6f}]")
            #     print(f"  Predictions > {THRESH}: {(y_hat > THRESH).sum().item()}/{y_hat.numel()}")
            
            # print(x.shape, y.shape, y_hat.shape)
            for k, fn in metric_fns.items():
                metrics[k].append(fn(y_hat, y).item())
            for k, fn in best_metric_fn.items():
                metrics[k].append(fn(y_hat, y).item())
            metrics_dict = {
                k: sum(v) / len(v) for k, v in metrics.items() if len(v) > 0
            }
            metrics_dict[f"max_sample_{list(best_metric_fn.keys())[0]}"] = max(
                metrics[list(best_metric_fn.keys())[0]]
            )
            pbar.set_postfix(metrics_dict)
        if interactive:
            show_val_samples(
                x.detach().cpu().numpy(),
                y.detach().cpu().numpy(),
                y_hat.detach().cpu().numpy(),
                train=True,
                model_save_path=model_save_path,
                model_name=model_name,
            )
        if scheduler:
            scheduler.step()
        # validation
        model.eval()
        val_predictions = []
        val_ground_truths = []
        
        with torch.no_grad():  # do not keep track of gradients
            for (x, y) in tqdm(eval_dataloader):
                # Move tensors to the same device as model
                x = x.to(device)
                y = y.to(device)
                
                # Fix 0.00392 values in validation too
                if torch.any((y > 0) & (y < 0.5)):
                    y = (y > 0.001).float()
                
                y_hat = model(x)  # forward pass
                loss = loss_fn(y_hat, y)

                # Store predictions and ground truth for threshold analysis
                val_predictions.append(y_hat.detach().cpu())
                val_ground_truths.append(y.detach().cpu())
                
                # log partial metrics
                metrics["val_loss"].append(loss.item())
                for k, fn in metric_fns.items():
                    metrics["val_" + k].append(fn(y_hat, y).item())
                for k, fn in best_metric_fn.items():
                    metrics["val_" + k].append(fn(y_hat, y).item())
        
        # test set evaluation
        model.eval()
        test_predictions = []
        test_ground_truths = []
        
        with torch.no_grad():  # do not keep track of gradients
            for (x, y) in tqdm(test_dataloader):
                # Move tensors to the same device as model
                x = x.to(device)
                y = y.to(device)
                
                # Fix 0.00392 values in test too
                if torch.any((y > 0) & (y < 0.5)):
                    y = (y > 0.001).float()
                
                y_hat = model(x)  # forward pass
                loss = loss_fn(y_hat, y)

                # Store predictions and ground truth for threshold analysis
                test_predictions.append(y_hat.detach().cpu())
                test_ground_truths.append(y.detach().cpu())
                
                # log partial metrics
                metrics["test_loss"].append(loss.item())
                for k, fn in metric_fns.items():
                    metrics["test_" + k].append(fn(y_hat, y).item())
                for k, fn in best_metric_fn.items():
                    metrics["test_" + k].append(fn(y_hat, y).item())

        # summarize metrics, log to tensorboard and display
        history[epoch] = {k: sum(v) / len(v) for k, v in metrics.items()}

        for k, v in history[epoch].items():
            writer.add_scalar(k, v, epoch)
        for k, v in history[epoch].items():
            log(f"\t- {k} = {v:.4f}")
            
        # 🎯 THRESHOLD ANALYSIS - Comprehensive evaluation at different thresholds
        log("\n🔍 Performing threshold analysis...")
        
        # Define consistent threshold list - include 1.0 since it often performs well
        threshold_list = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]
        log(f"🔍 Using thresholds: {threshold_list}")
        
        # Combine all validation predictions and ground truths
        if val_predictions and val_ground_truths:
            val_pred_combined = torch.cat(val_predictions, dim=0)
            val_gt_combined = torch.cat(val_ground_truths, dim=0)
            
            # Perform threshold analysis on validation set
            val_analysis = analyze_threshold_performance(
                val_pred_combined, val_gt_combined,
                thresholds=threshold_list,
                metrics=['dice', 'iou', 'sensitivity', 'specificity']
            )
            print_threshold_analysis(val_analysis, f"VALIDATION - Epoch {epoch+1}/{n_epochs}")
            
            # Get optimal threshold for Dice
            optimal_dice_thresh, optimal_dice_score = get_optimal_threshold(
                val_pred_combined, val_gt_combined, metric='dice', thresholds=threshold_list
            )
            log(f"📊 Optimal Dice threshold: {optimal_dice_thresh:.3f} (score: {optimal_dice_score:.4f})")
            
            # Debug: Print the validation analysis best thresholds for comparison
            if 'best_thresholds' in val_analysis and 'dice' in val_analysis['best_thresholds']:
                debug_best = val_analysis['best_thresholds']['dice']
                log(f"🔍 DEBUG - Val Analysis best: threshold {debug_best['threshold']:.3f}, score {debug_best['score']:.4f}")
            
            current_val_dice = optimal_dice_score
            current_val_threshold = optimal_dice_thresh
        else:
            current_val_dice = 0.0
            current_val_threshold = 0.5
        
        # Combine all test predictions and ground truths
        if test_predictions and test_ground_truths:
            test_pred_combined = torch.cat(test_predictions, dim=0)
            test_gt_combined = torch.cat(test_ground_truths, dim=0)
            
            # Perform threshold analysis on test set
            test_analysis = analyze_threshold_performance(
                test_pred_combined, test_gt_combined,
                thresholds=threshold_list,
                metrics=['dice', 'iou', 'sensitivity', 'specificity']
            )
            print_threshold_analysis(test_analysis, f"TEST - Epoch {epoch+1}/{n_epochs}")
            
            # Get optimal threshold for Dice on test set
            test_optimal_dice_thresh, test_optimal_dice_score = get_optimal_threshold(
                test_pred_combined, test_gt_combined, metric='dice', thresholds=threshold_list
            )
            log(f"📊 Test Optimal Dice threshold: {test_optimal_dice_thresh:.3f} (score: {test_optimal_dice_score:.4f})")
            
            # Debug: Print the test analysis best thresholds for comparison  
            if 'best_thresholds' in test_analysis and 'dice' in test_analysis['best_thresholds']:
                debug_best = test_analysis['best_thresholds']['dice']
                log(f"🔍 DEBUG - Test Analysis best: threshold {debug_best['threshold']:.3f}, score {debug_best['score']:.4f}")
            
            current_test_dice = test_optimal_dice_score
            current_test_threshold = test_optimal_dice_thresh
            
            # Check if this is the best validation Dice we've seen
            if current_val_dice > best_val_dice_overall:
                best_val_dice_overall = current_val_dice
                best_val_dice_epoch = epoch + 1
                best_val_dice_threshold = current_val_threshold
                corresponding_test_dice = current_test_dice
                corresponding_test_threshold = current_test_threshold
                
                log(f"🌟 NEW BEST VALIDATION DICE! {current_val_dice:.4f} at threshold {current_val_threshold:.1f}")
                log(f"   Corresponding test Dice: {current_test_dice:.4f} at threshold {current_test_threshold:.1f}")
                
                # Save model when best validation dice is found
                if save_state:
                    if model_save_path:
                        best_model_path = pjoin(
                            model_save_path,
                            "checkpoints",
                            model_name,
                            f"best_val_dice_{current_val_dice:.4f}_test_dice_{current_test_dice:.4f}_epoch_{epoch}.pt",
                        )
                    else:
                        best_model_path = pjoin(
                            "checkpoints",
                            model_name,
                            f"best_val_dice_{current_val_dice:.4f}_test_dice_{current_test_dice:.4f}_epoch_{epoch}.pt",
                        )
                    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_val_dice": current_val_dice,
                            "best_val_dice_threshold": current_val_threshold,
                            "corresponding_test_dice": current_test_dice,
                            "corresponding_test_threshold": current_test_threshold,
                            "best_val_dice_overall": best_val_dice_overall,
                            "best_val_dice_epoch": best_val_dice_epoch,
                        },
                        best_model_path,
                    )
                    
                    # Manage checkpoints to keep only max_saved_models
                    checkpoint_dir = os.path.dirname(best_model_path)
                    manage_model_checkpoints(checkpoint_dir, max_saved_models)
            
            # Log optimal thresholds to tensorboard
            if val_predictions and val_ground_truths:
                writer.add_scalar('optimal_dice_threshold_val', current_val_threshold, epoch)
                writer.add_scalar('optimal_dice_score_val', current_val_dice, epoch)
            writer.add_scalar('optimal_dice_threshold_test', test_optimal_dice_thresh, epoch)
            writer.add_scalar('optimal_dice_score_test', test_optimal_dice_score, epoch)
            
            # Log best overall metrics
            writer.add_scalar('best_val_dice_overall', best_val_dice_overall, epoch)
            writer.add_scalar('corresponding_test_dice', corresponding_test_dice, epoch)
            
        else:
            current_test_dice = 0.0
            current_test_threshold = 0.5
            
        # Print comprehensive epoch summary
        log(f"\n{'='*80}")
        log(f"📈 EPOCH {epoch+1}/{n_epochs} SUMMARY")
        log(f"{'='*80}")
        log(f"Current Validation Dice: {current_val_dice:.4f} (threshold: {current_val_threshold:.1f})")
        log(f"Current Test Dice:       {current_test_dice:.4f} (threshold: {current_test_threshold:.1f})")
        log(f"")
        log(f"🏆 BEST VALIDATION DICE ACROSS ALL EPOCHS:")
        log(f"   Best Val Dice:        {best_val_dice_overall:.4f} (epoch {best_val_dice_epoch}, threshold: {best_val_dice_threshold:.1f})")
        log(f"   Corresponding Test:   {corresponding_test_dice:.4f} (threshold: {corresponding_test_threshold:.1f})")
        if epoch + 1 > 1:
            improvement = current_val_dice - best_val_dice_overall if current_val_dice != best_val_dice_overall else 0
            log(f"   Current vs Best:      {improvement:+.4f}")
        log(f"{'='*80}\n")
            
        if interactive:
            show_val_samples(
                x.detach().cpu().numpy(),
                y.detach().cpu().numpy(),
                y_hat.detach().cpu().numpy(),
                model_save_path=model_save_path,
                model_name=model_name,
            )

        best_metric_key = f"test_{list(best_metric_fn.keys())[0]}"
        epoch_best_metric_fn_val = history[epoch][best_metric_key]

        plt.plot([v["loss"] for k, v in history.items()], label="Training Loss")
        plt.plot([v["val_loss"] for k, v in history.items()], label="Validation Loss")
        plt.plot([v["test_loss"] for k, v in history.items()], label="Test Loss")
        plt.ylabel("Loss")
        plt.xlabel("Epochs")
        plt.legend()
        plt.savefig(f"./code/models/baselines/plots/loss_{model_name}_{t}.png")
        plt.close()

        # Note: Model saving is now handled in the validation dice check above

    log("Finished Training")
    
    # Print final training summary with best validation Dice results
    log(f"\n{'🎯 TRAINING COMPLETED 🎯':^80}")
    log(f"{'='*80}")
    log(f"Total epochs trained: {n_epochs}")
    log(f"")
    log(f"🏆 BEST VALIDATION DICE PERFORMANCE:")
    log(f"   Best Val Dice:        {best_val_dice_overall:.4f}")
    log(f"   Achieved at epoch:    {best_val_dice_epoch}")
    log(f"   Optimal threshold:    {best_val_dice_threshold:.2f}")
    log(f"")
    log(f"🎯 CORRESPONDING TEST PERFORMANCE:")
    log(f"   Test Dice:           {corresponding_test_dice:.4f}")
    log(f"   Test threshold:      {corresponding_test_threshold:.2f}")
    log(f"")
    log(f"📊 PERFORMANCE SUMMARY:")
    if best_val_dice_overall > 0.8:
        log(f"   🟢 Excellent performance (Dice > 0.8)")
    elif best_val_dice_overall > 0.7:
        log(f"   🟡 Good performance (Dice > 0.7)")
    else:
        log(f"   🔴 Room for improvement (Dice <= 0.7)")
    log(f"{'='*80}")
    
    # plot loss curves
    plt.plot([v["loss"] for k, v in history.items()], label="Training Loss")
    plt.plot([v["val_loss"] for k, v in history.items()], label="Validation Loss")
    plt.plot([v["test_loss"] for k, v in history.items()], label="Test Loss")
    plt.ylabel("Loss")
    plt.xlabel("Epochs")
    plt.legend()
    plt.savefig(f"./code/models/baselines/plots/loss_{model_name}_{t}.png")
    plt.close()
    if interactive:
        plt.show()

    if save_state:
        if n_epochs != 0:
            # Here we check if the model was trained for more than 0 epochs
            # If so, we save the model with the best metric (if any improvement was made)
            # If not the returned path will be None for debugging purposes
            if best_model_path:
                log(f"Path to best model: {best_model_path}")
                return best_model_path
            else:
                log("No model improvement found during training - no new checkpoint saved")
                return None
        else:
            log("No epochs trained - no model saved")
            return None
    else:
        log("Model saving disabled")
        return None
