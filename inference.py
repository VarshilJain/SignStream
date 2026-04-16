"""
Inference Utilities for Sign Language Recognition
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.transformer import TransformerEncoder, SequenceSmoother
from src.utils import (
    load_checkpoint,
    decode_ctc,
    create_vocabulary_reverse,
    idx_to_label,
    smooth_predictions,
    segment_sequence
)
from src.feature_extractor import SequenceBuffer


class SignLanguageRecognizer:
    """Real-time sign language recognizer"""
    
    def __init__(
        self,
        model_path: str,
        vocabulary: Dict[str, int],
        device: str = "auto",
        use_ctc: bool = True,
        sequence_length: int = 30,
        feature_dim: int = 126,
        smoothing_window: int = 5,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize recognizer
        
        Args:
            model_path: Path to model checkpoint
            vocabulary: Vocabulary dictionary (label -> index)
            device: Device to run inference on
            use_ctc: Whether model uses CTC loss
            sequence_length: Sequence length for inference
            feature_dim: Feature dimension
            smoothing_window: Smoothing window size
            confidence_threshold: Confidence threshold for predictions
        """
        self.device = self._get_device(device)
        self.use_ctc = use_ctc
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.confidence_threshold = confidence_threshold
        
        # Load vocabulary
        self.vocabulary = vocabulary
        self.idx_to_label = create_vocabulary_reverse(vocabulary)
        self.vocab_size = len(vocabulary)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model parameters from checkpoint
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            # Infer parameters from state dict
            d_model = state_dict.get("input_projection.weight", torch.empty(256, feature_dim)).shape[0]
            vocab_size = state_dict.get("output_projection.weight", torch.empty(vocab_size, d_model)).shape[0]
        else:
            d_model = 256
            vocab_size = self.vocab_size
        
        # Create model
        self.model = TransformerEncoder(
            input_dim=feature_dim,
            d_model=d_model,
            vocab_size=vocab_size,
            use_ctc=use_ctc
        ).to(self.device)
        
        # Load weights
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        
        # Initialize smoother
        self.smoother = SequenceSmoother(
            vocab_size=vocab_size,
            blank_idx=0,
            window_size=smoothing_window,
            threshold=confidence_threshold
        )
        
        # Sequence buffer
        self.buffer = SequenceBuffer(
            max_length=sequence_length * 2,
            feature_dim=feature_dim,
            sequence_length=sequence_length
        )
    
    def _get_device(self, device: str) -> torch.device:
        """Determine device"""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device)
    
    def predict_sequence(
        self,
        sequence: np.ndarray,
        return_probs: bool = False
    ) -> Union[str, Tuple[str, float]]:
        """
        Predict label for a sequence
        
        Args:
            sequence: Feature sequence of shape (seq_len, feature_dim)
            return_probs: Whether to return probabilities
        
        Returns:
            Predicted label (and confidence if return_probs=True)
        """
        # Convert to tensor
        sequence_tensor = torch.from_numpy(sequence).float().unsqueeze(0).to(self.device)  # (1, seq_len, feature_dim)
        
        with torch.no_grad():
            # Forward pass
            outputs = self.model(sequence_tensor)  # (1, seq_len, vocab_size) or (seq_len, 1, vocab_size)
            
            if self.use_ctc:
                # CTC decoding
                if outputs.dim() == 3 and outputs.size(0) == 1:
                    # (1, seq_len, vocab_size) -> (seq_len, vocab_size)
                    outputs = outputs.squeeze(0)
                elif outputs.dim() == 3:
                    # (seq_len, 1, vocab_size) -> (seq_len, vocab_size)
                    outputs = outputs.squeeze(1)
                
                # Decode
                decoded_indices = decode_ctc(outputs, blank_idx=0)
                
                if len(decoded_indices) == 0:
                    label = "<blank>"
                    confidence = 0.0
                else:
                    # Get most common prediction
                    from collections import Counter
                    most_common = Counter(decoded_indices).most_common(1)[0]
                    pred_idx = most_common[0]
                    label = self.idx_to_label.get(pred_idx, "<unk>")
                    confidence = most_common[1] / len(decoded_indices)
            else:
                # Cross-entropy (mean pooling)
                if outputs.dim() == 3 and outputs.size(0) == 1:
                    # (1, seq_len, vocab_size)
                    outputs = outputs.squeeze(0)  # (seq_len, vocab_size)
                
                # Average pooling
                probs = torch.softmax(outputs, dim=1).mean(dim=0)  # (vocab_size,)
                pred_idx = torch.argmax(probs).item()
                label = self.idx_to_label.get(pred_idx, "<unk>")
                confidence = probs[pred_idx].item()
        
        if return_probs:
            return label, confidence
        return label
    
    def predict_frame(
        self,
        features: np.ndarray,
        use_smoothing: bool = True
    ) -> Tuple[str, float]:
        """
        Predict label for a single frame (appends to buffer)
        
        Args:
            features: Feature vector of shape (feature_dim,)
            use_smoothing: Whether to use temporal smoothing
        
        Returns:
            (predicted_label, confidence)
        """
        # Append to buffer
        self.buffer.append(features)
        
        # Check if buffer is ready
        if not self.buffer.is_ready():
            return "<blank>", 0.0
        
        # Get sequence
        sequence = self.buffer.get_sequence()
        
        # Predict
        label, confidence = self.predict_sequence(sequence, return_probs=True)
        
        # Apply smoothing
        if use_smoothing:
            # Get raw logits for smoothing
            sequence_tensor = torch.from_numpy(sequence).float().unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(sequence_tensor)
                
                if outputs.dim() == 3:
                    if outputs.size(0) == 1:
                        outputs = outputs.squeeze(0)  # (seq_len, vocab_size)
                    elif outputs.size(1) == 1:
                        outputs = outputs.squeeze(1)  # (seq_len, vocab_size)
                
                # Get last frame logits
                last_logits = outputs[-1].cpu().numpy()
                
                # Apply smoother
                pred_idx, smoothed_conf = self.smoother.smooth(last_logits)
                
                if pred_idx != 0:  # Not blank
                    label = self.idx_to_label.get(pred_idx, "<unk>")
                    confidence = smoothed_conf
        
        return label, confidence
    
    def reset(self):
        """Reset buffer and smoother"""
        self.buffer.reset()
        self.smoother.reset()
    
    def export_onnx(self, output_path: str):
        """Export model to ONNX"""
        self.model.export_onnx(output_path, input_shape=(1, self.sequence_length, self.feature_dim))
    
    def export_torchscript(self, output_path: str):
        """Export model to TorchScript"""
        self.model.export_torchscript(output_path, input_shape=(1, self.sequence_length, self.feature_dim))

