"""
Utility Functions for Sign Language Recognition
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import json


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: Dict,
    val_metrics: Dict,
    best_val_acc: float = 0.0,
    vocabulary: Optional[Dict] = None,
    **kwargs
):
    """Save model checkpoint"""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_val_acc": best_val_acc,
        "vocabulary": vocabulary,
        **kwargs
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu")
) -> Dict:
    """Load model checkpoint"""
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    print(f"Checkpoint loaded from {path}")
    return checkpoint


def calculate_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict:
    """Calculate classification metrics"""
    accuracy = (predictions == targets).mean()
    
    return {
        "accuracy": float(accuracy)
    }


def decode_ctc(sequence: torch.Tensor, blank_idx: int = 0) -> List[int]:
    """
    Decode CTC sequence (simple greedy decoding)
    
    Args:
        sequence: Tensor of shape (seq_len, vocab_size) or (seq_len,)
        blank_idx: Blank token index
    
    Returns:
        Decoded sequence (list of token indices)
    """
    if sequence.dim() == 2:
        # (seq_len, vocab_size) -> (seq_len,)
        sequence = torch.argmax(sequence, dim=1)
    
    # Remove consecutive duplicates and blanks
    decoded = []
    prev_token = None
    
    for token in sequence:
        token = token.item()
        if token != blank_idx and token != prev_token:
            decoded.append(token)
        prev_token = token
    
    return decoded


def ctc_decode_batch(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_idx: int = 0
) -> List[List[int]]:
    """
    Decode CTC sequences for a batch
    
    Args:
        log_probs: Tensor of shape (seq_len, batch, vocab_size)
        input_lengths: Tensor of shape (batch,)
        blank_idx: Blank token index
    
    Returns:
        List of decoded sequences (one per batch item)
    """
    batch_size = log_probs.size(1)
    decoded_batch = []
    
    for i in range(batch_size):
        seq_len = input_lengths[i].item()
        sequence = log_probs[:seq_len, i, :]  # (seq_len, vocab_size)
        decoded = decode_ctc(sequence, blank_idx=blank_idx)
        decoded_batch.append(decoded)
    
    return decoded_batch


def create_vocabulary_reverse(vocabulary: Dict[str, int]) -> Dict[int, str]:
    """Create reverse vocabulary (index -> label)"""
    return {idx: label for label, idx in vocabulary.items()}


def idx_to_label(indices: List[int], idx_to_word: Dict[int, str]) -> List[str]:
    """Convert token indices to labels"""
    return [idx_to_word.get(idx, "<unk>") for idx in indices]


def smooth_predictions(
    predictions: np.ndarray,
    window_size: int = 5,
    method: str = "moving_average"
) -> np.ndarray:
    """
    Smooth predictions using temporal smoothing
    
    Args:
        predictions: Array of shape (seq_len,) or (seq_len, vocab_size)
        window_size: Smoothing window size
        method: "moving_average" or "median"
    
    Returns:
        Smoothed predictions
    """
    if predictions.ndim == 1:
        # (seq_len,)
        if method == "moving_average":
            kernel = np.ones(window_size) / window_size
            smoothed = np.convolve(predictions, kernel, mode="same")
        elif method == "median":
            from scipy import ndimage
            smoothed = ndimage.median_filter(predictions, size=window_size)
        else:
            raise ValueError(f"Unknown method: {method}")
    else:
        # (seq_len, vocab_size)
        smoothed = np.zeros_like(predictions)
        for i in range(predictions.shape[1]):
            smoothed[:, i] = smooth_predictions(predictions[:, i], window_size, method)
    
    return smoothed


def segment_sequence(
    predictions: np.ndarray,
    blank_idx: int = 0,
    min_segment_length: int = 5,
    confidence_threshold: float = 0.5
) -> List[Tuple[int, int, int]]:
    """
    Segment sequence into word boundaries
    
    Args:
        predictions: Array of shape (seq_len,) or (seq_len, vocab_size)
        blank_idx: Blank token index
        min_segment_length: Minimum segment length
        confidence_threshold: Confidence threshold
    
    Returns:
        List of segments [(start_idx, end_idx, predicted_token), ...]
    """
    if predictions.ndim == 2:
        # Get token predictions
        token_preds = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)
    else:
        token_preds = predictions
        confidences = np.ones(len(predictions))
    
    segments = []
    current_token = None
    start_idx = None
    
    for i, (token, conf) in enumerate(zip(token_preds, confidences)):
        if token != blank_idx and conf >= confidence_threshold:
            if token == current_token:
                # Continue segment
                continue
            else:
                # End previous segment
                if current_token is not None and start_idx is not None:
                    end_idx = i - 1
                    if end_idx - start_idx >= min_segment_length:
                        segments.append((start_idx, end_idx, current_token))
                
                # Start new segment
                current_token = token
                start_idx = i
        else:
            # Blank or low confidence
            if current_token is not None and start_idx is not None:
                end_idx = i - 1
                if end_idx - start_idx >= min_segment_length:
                    segments.append((start_idx, end_idx, current_token))
                current_token = None
                start_idx = None
    
    # Handle last segment
    if current_token is not None and start_idx is not None:
        end_idx = len(token_preds) - 1
        if end_idx - start_idx >= min_segment_length:
            segments.append((start_idx, end_idx, current_token))
    
    return segments


def export_model_to_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, ...] = (1, 30, 126),
    device: torch.device = torch.device("cpu")
):
    """Export model to ONNX format"""
    model.eval()
    dummy_input = torch.randn(input_shape).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 1: 'seq_len'},
            'output': {0: 'batch_size', 1: 'seq_len'}
        },
        opset_version=13,
        do_constant_folding=True
    )
    print(f"Model exported to ONNX: {output_path}")


def export_model_to_torchscript(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, ...] = (1, 30, 126),
    device: torch.device = torch.device("cpu")
):
    """Export model to TorchScript format"""
    model.eval()
    dummy_input = torch.randn(input_shape).to(device)
    
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    print(f"Model exported to TorchScript: {output_path}")

