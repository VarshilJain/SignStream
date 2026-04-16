"""
Transformer Encoder Model for Sign Language Recognition
Supports CTC and Cross-Entropy Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of model embeddings
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """Transformer Encoder for sequence-to-sequence sign language recognition"""
    
    def __init__(
        self,
        input_dim: int = 63,  # 21 keypoints * 3 (x, y, z)
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        vocab_size: int = 100,  # Vocabulary size (including blank for CTC)
        max_seq_len: int = 512,
        use_ctc: bool = True
    ):
        """
        Args:
            input_dim: Input feature dimension (keypoints * 3)
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of encoder layers
            dim_feedforward: Feedforward dimension
            dropout: Dropout probability
            vocab_size: Output vocabulary size
            max_seq_len: Maximum sequence length
            use_ctc: Whether to use CTC loss (True) or CrossEntropy (False)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.use_ctc = use_ctc
        self.max_seq_len = max_seq_len
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False  # (seq_len, batch, features)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            mask: Padding mask of shape (batch_size, seq_len), True for padding
        
        Returns:
            Output tensor of shape (batch_size, seq_len, vocab_size) if not CTC,
            or (seq_len, batch_size, vocab_size) if CTC
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input to d_model
        x = self.input_projection(x)  # (batch, seq_len, d_model)
        
        # Transpose for transformer: (seq_len, batch, d_model)
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Create attention mask if padding mask provided
        if mask is not None:
            # Convert padding mask to attention mask
            # mask: (batch, seq_len), True for padding
            # attn_mask: (seq_len, seq_len), True for positions to ignore
            src_key_padding_mask = mask  # (batch, seq_len)
        else:
            src_key_padding_mask = None
        
        # Apply transformer encoder
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # Layer norm
        x = self.layer_norm(x)
        
        # Project to vocabulary
        x = self.output_projection(x)  # (seq_len, batch, vocab_size)
        
        # For CTC, return as (seq_len, batch, vocab_size)
        # For CE, transpose to (batch, seq_len, vocab_size)
        if not self.use_ctc:
            x = x.transpose(0, 1)  # (batch, seq_len, vocab_size)
        
        return x
    
    def export_onnx(self, output_path: str, input_shape: Tuple[int, int] = (1, 30, 63)):
        """Export model to ONNX format"""
        self.eval()
        dummy_input = torch.randn(input_shape)
        
        torch.onnx.export(
            self,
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
    
    def export_torchscript(self, output_path: str, input_shape: Tuple[int, int] = (1, 30, 63)):
        """Export model to TorchScript format"""
        self.eval()
        dummy_input = torch.randn(input_shape)
        
        traced_model = torch.jit.trace(self, dummy_input)
        traced_model.save(output_path)
        print(f"Model exported to TorchScript: {output_path}")


class CTCLossWithPadding(nn.Module):
    """CTC Loss with proper padding handling"""
    
    def __init__(self, blank: int = 0, reduction: str = 'mean'):
        """
        Args:
            blank: Blank token index (usually 0)
            reduction: 'mean' or 'none'
        """
        super().__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank, reduction=reduction, zero_infinity=True)
        self.blank = blank
    
    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            log_probs: (seq_len, batch, vocab_size) - log probabilities
            targets: (batch, max_target_len) - target sequence (padded)
            input_lengths: (batch,) - actual sequence lengths
            target_lengths: (batch,) - actual target lengths
        """
        # CTC expects log_probs in (seq_len, batch, vocab_size)
        if log_probs.dim() == 3 and log_probs.size(0) != log_probs.size(1):
            # Already in correct format
            pass
        else:
            # Assume (batch, seq_len, vocab_size) and transpose
            log_probs = log_probs.transpose(0, 1)
        
        return self.ctc_loss(log_probs, targets, input_lengths, target_lengths)


class SequenceSmoother:
    """Post-processing for sequence predictions with smoothing"""
    
    def __init__(
        self,
        vocab_size: int,
        blank_idx: int = 0,
        window_size: int = 5,
        threshold: float = 0.5
    ):
        """
        Args:
            vocab_size: Vocabulary size
            blank_idx: Blank token index
            window_size: Smoothing window size
            threshold: Confidence threshold for predictions
        """
        self.vocab_size = vocab_size
        self.blank_idx = blank_idx
        self.window_size = window_size
        self.threshold = threshold
        self.buffer = []
    
    def smooth(self, logits: np.ndarray) -> Tuple[int, float]:
        """
        Apply temporal smoothing to predictions
        
        Args:
            logits: Current frame logits (vocab_size,)
        
        Returns:
            (predicted_token, confidence)
        """
        probs = torch.softmax(torch.tensor(logits), dim=0).numpy()
        self.buffer.append(probs)
        
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        
        # Average probabilities over window
        if len(self.buffer) > 0:
            avg_probs = np.mean(self.buffer, axis=0)
            predicted_idx = np.argmax(avg_probs)
            confidence = float(avg_probs[predicted_idx])
            
            # Filter blank tokens below threshold
            if predicted_idx == self.blank_idx and confidence < self.threshold:
                # Get second best
                sorted_indices = np.argsort(avg_probs)[::-1]
                for idx in sorted_indices:
                    if idx != self.blank_idx:
                        predicted_idx = idx
                        confidence = float(avg_probs[idx])
                        break
            
            return predicted_idx, confidence
        
        return self.blank_idx, 0.0
    
    def reset(self):
        """Reset smoothing buffer"""
        self.buffer = []

