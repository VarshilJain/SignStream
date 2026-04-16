"""
Test Model Performance and Generate Metrics
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, cohen_kappa_score
)
import json
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models.transformer import TransformerEncoder
from src.dataset import SignLanguageDataset, VocabularyBuilder, collate_fn
from src.utils import load_checkpoint
from src.train import validate


def evaluate_model(
    model_path: str,
    data_root: str,
    vocab_path: str = None,
    batch_size: int = 8,
    device: str = "auto",
    use_ctc: bool = False,
    sequence_length: int = 30,
    feature_dim: int = 126
):
    """
    Evaluate model and generate comprehensive metrics
    
    Args:
        model_path: Path to model checkpoint
        data_root: Dataset root directory
        vocab_path: Path to vocabulary JSON file
        batch_size: Batch size for evaluation
        device: Device (auto, cpu, cuda)
        use_ctc: Whether model uses CTC loss
        sequence_length: Sequence length
        feature_dim: Feature dimension
    """
    # Device
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    print(f"Using device: {device}")
    print("="*80)
    
    # Load vocabulary
    if vocab_path and Path(vocab_path).exists():
        vocabulary = VocabularyBuilder.load(vocab_path)
    else:
        checkpoint = torch.load(model_path, map_location=device)
        if 'vocabulary' in checkpoint:
            vocabulary = checkpoint['vocabulary']
        else:
            vocabulary = VocabularyBuilder.build_from_dataset(data_root, mode="video")
    
    vocab_size = len(vocabulary)
    idx_to_label = {v: k for k, v in vocabulary.items()}
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {vocabulary}")
    print("="*80)
    
    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get model parameters from checkpoint
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        # Infer d_model from state dict
        d_model = state_dict.get("input_projection.weight", torch.empty(256, feature_dim)).shape[0]
        # Infer max_seq_len from positional encoding
        if "pos_encoder.pe" in state_dict:
            max_seq_len = state_dict["pos_encoder.pe"].shape[0]
        else:
            max_seq_len = sequence_length
    else:
        d_model = 256
        max_seq_len = sequence_length
    
    print(f"Model parameters: d_model={d_model}, max_seq_len={max_seq_len}, vocab_size={vocab_size}")
    
    model = TransformerEncoder(
        input_dim=feature_dim,
        d_model=d_model,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        use_ctc=use_ctc
    ).to(device)
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("="*80)
    
    # Create test dataset (use entire dataset for testing)
    print("\nLoading test dataset...")
    test_dataset = SignLanguageDataset(
        data_root=data_root,
        vocabulary=vocabulary,
        sequence_length=sequence_length,
        mode="video",
        augment=False,  # No augmentation for testing
        cache_features=True
    )
    
    print(f"Test dataset size: {len(test_dataset)}")
    print("="*80)
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Evaluate
    print("\n" + "="*80)
    print("EVALUATING MODEL")
    print("="*80)
    
    all_predictions = []
    all_labels = []
    all_label_strs = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            sequences = batch["sequences"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)
            label_strs = batch["label_strs"]
            
            # Forward pass
            outputs = model(sequences, mask=masks)
            
            if use_ctc:
                # CTC decoding - output shape is (seq_len, batch, vocab_size)
                # Transpose to (batch, seq_len, vocab_size) for easier processing
                if outputs.dim() == 3:
                    seq_len, current_batch, vocab_sz = outputs.shape
                    # Check if shape is (seq_len, batch, vocab_size) - CTC format
                    # If first dim is sequence length (typically 30) and second is batch
                    if seq_len <= sequence_length and seq_len != current_batch:
                        outputs = outputs.transpose(0, 1)  # -> (batch, seq_len, vocab_size)
                
                # Now outputs should be (batch, seq_len, vocab_size)
                # Get predictions from sequence: (batch, seq_len)
                predictions = torch.argmax(outputs, dim=2)  # (batch, seq_len)
                # Get most common prediction per sample (mode across sequence dimension)
                pred_labels = torch.mode(predictions, dim=1)[0]  # (batch,)
            else:
                # Cross-entropy (mean pooling)
                mask_expanded = (~masks).unsqueeze(2).float()
                pooled_outputs = (outputs * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
                pred_labels = torch.argmax(pooled_outputs, dim=1)
            
            all_predictions.extend(pred_labels.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_label_strs.extend(label_strs)
    
    # Convert to numpy arrays
    predictions = np.array(all_predictions)
    labels = np.array(all_labels)
    
    print(f"\nTotal samples evaluated: {len(predictions)}")
    
    # Calculate metrics
    print("\n" + "="*80)
    print("PERFORMANCE METRICS")
    print("="*80)
    
    # Overall accuracy
    accuracy = accuracy_score(labels, predictions)
    print(f"\n📊 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Per-class metrics
    label_names = [idx_to_label[label] for label in sorted(vocabulary.values()) if idx_to_label[label] not in ["<blank>", "<unk>"]]
    
    # Filter out blank and unk from predictions and labels
    valid_mask = (labels != 0) & (labels != 1)  # Not blank or unk
    if valid_mask.sum() > 0:
        valid_predictions = predictions[valid_mask]
        valid_labels = labels[valid_mask]
        
        # Filter predictions that are not blank/unk
        valid_pred_mask = (valid_predictions != 0) & (valid_predictions != 1)
        if valid_pred_mask.sum() > 0:
            # Replace blank/unk predictions with most common class
            valid_predictions[~valid_pred_mask] = np.bincount(valid_labels).argmax()
        
        # Precision, Recall, F1
        precision = precision_score(valid_labels, valid_predictions, average='weighted', zero_division=0)
        recall = recall_score(valid_labels, valid_predictions, average='weighted', zero_division=0)
        f1 = f1_score(valid_labels, valid_predictions, average='weighted', zero_division=0)
        
        print(f"\n📈 Weighted Metrics:")
        print(f"  Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"  F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        
        # Macro average
        precision_macro = precision_score(valid_labels, valid_predictions, average='macro', zero_division=0)
        recall_macro = recall_score(valid_labels, valid_predictions, average='macro', zero_division=0)
        f1_macro = f1_score(valid_labels, valid_predictions, average='macro', zero_division=0)
        
        print(f"\n📈 Macro Average Metrics:")
        print(f"  Precision: {precision_macro:.4f} ({precision_macro*100:.2f}%)")
        print(f"  Recall:    {recall_macro:.4f} ({recall_macro*100:.2f}%)")
        print(f"  F1-Score:  {f1_macro:.4f} ({f1_macro*100:.2f}%)")
        
        # Cohen's Kappa
        kappa = cohen_kappa_score(valid_labels, valid_predictions)
        print(f"\n📊 Cohen's Kappa: {kappa:.4f}")
        
        # Per-class metrics
        print(f"\n📋 Per-Class Performance:")
        print("-" * 80)
        
        precision_per_class = precision_score(valid_labels, valid_predictions, average=None, zero_division=0)
        recall_per_class = recall_score(valid_labels, valid_predictions, average=None, zero_division=0)
        f1_per_class = f1_score(valid_labels, valid_predictions, average=None, zero_division=0)
        
        unique_labels = sorted(np.unique(valid_labels))
        for i, label_idx in enumerate(unique_labels):
            if label_idx in idx_to_label:
                label_name = idx_to_label[label_idx]
                if label_name not in ["<blank>", "<unk>"]:
                    count = (valid_labels == label_idx).sum()
                    correct = ((valid_labels == label_idx) & (valid_predictions == label_idx)).sum()
                    class_acc = correct / count if count > 0 else 0
                    
                    if i < len(precision_per_class):
                        prec = precision_per_class[i]
                        rec = recall_per_class[i]
                        f1 = f1_per_class[i]
                    else:
                        prec = rec = f1 = 0.0
                    
                    print(f"\n  Class: {label_name}")
                    print(f"    Samples: {count}")
                    print(f"    Correct: {correct}")
                    print(f"    Accuracy: {class_acc:.4f} ({class_acc*100:.2f}%)")
                    print(f"    Precision: {prec:.4f} ({prec*100:.2f}%)")
                    print(f"    Recall:    {rec:.4f} ({rec*100:.2f}%)")
                    print(f"    F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        
        # Confusion Matrix
        print(f"\n📊 Confusion Matrix:")
        print("-" * 80)
        
        cm = confusion_matrix(valid_labels, valid_predictions, labels=unique_labels)
        
        # Print header
        print("\n         Predicted:")
        print("        ", end="")
        for label_idx in unique_labels:
            if label_idx in idx_to_label:
                label_name = idx_to_label[label_idx]
                if label_name not in ["<blank>", "<unk>"]:
                    print(f"{label_name[:8]:>12}", end="")
        print()
        
        # Print matrix
        for i, label_idx in enumerate(unique_labels):
            if label_idx in idx_to_label:
                label_name = idx_to_label[label_idx]
                if label_name not in ["<blank>", "<unk>"]:
                    print(f"True: {label_name[:8]:8} ", end="")
                    for j, pred_idx in enumerate(unique_labels):
                        if pred_idx in idx_to_label and idx_to_label[pred_idx] not in ["<blank>", "<unk>"]:
                            print(f"{cm[i, j]:12}", end="")
                    print()
        
        # Classification Report
        print(f"\n📋 Detailed Classification Report:")
        print("-" * 80)
        
        label_names_list = [idx_to_label[label_idx] for label_idx in unique_labels 
                           if label_idx in idx_to_label and idx_to_label[label_idx] not in ["<blank>", "<unk>"]]
        
        report = classification_report(
            valid_labels, valid_predictions,
            target_names=label_names_list,
            labels=unique_labels[:len(label_names_list)],
            zero_division=0
        )
        print(report)
        
        # Error Analysis
        print(f"\n🔍 Error Analysis:")
        print("-" * 80)
        
        errors = []
        for i in range(len(valid_labels)):
            if valid_labels[i] != valid_predictions[i]:
                true_label = idx_to_label.get(valid_labels[i], "Unknown")
                pred_label = idx_to_label.get(valid_predictions[i], "Unknown")
                errors.append((true_label, pred_label))
        
        if len(errors) > 0:
            error_counts = defaultdict(int)
            for true, pred in errors:
                error_counts[f"{true} → {pred}"] += 1
            
            print(f"\n  Total Errors: {len(errors)} ({len(errors)/len(valid_labels)*100:.2f}%)")
            print(f"\n  Error Breakdown:")
            for error_type, count in sorted(error_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"    {error_type}: {count}")
        else:
            print("\n  ✅ No errors found! Perfect classification!")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test Model Performance")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str, default="./dataset", help="Dataset root directory")
    parser.add_argument("--vocab_path", type=str, default=None, help="Path to vocabulary JSON file")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--use_ctc", action="store_true", help="Use CTC loss")
    parser.add_argument("--sequence_length", type=int, default=30, help="Sequence length")
    parser.add_argument("--feature_dim", type=int, default=126, help="Feature dimension")
    
    args = parser.parse_args()
    
    evaluate_model(
        model_path=args.model_path,
        data_root=args.data_root,
        vocab_path=args.vocab_path,
        batch_size=args.batch_size,
        device=args.device,
        use_ctc=args.use_ctc,
        sequence_length=args.sequence_length,
        feature_dim=args.feature_dim
    )


if __name__ == "__main__":
    main()

