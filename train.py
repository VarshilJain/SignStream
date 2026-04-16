"""
Training Script for Sign Language Recognition Model
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
from typing import Dict, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.transformer import TransformerEncoder, CTCLossWithPadding
from src.dataset import SignLanguageDataset, VocabularyBuilder, collate_fn
from src.utils import save_checkpoint, load_checkpoint, calculate_metrics


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    use_ctc: bool = True,
    epoch: int = 0,
    writer: Optional[SummaryWriter] = None
) -> Dict[str, float]:
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        sequences = batch["sequences"].to(device)  # (batch, seq_len, feature_dim)
        labels = batch["labels"].to(device)  # (batch,)
        masks = batch["masks"].to(device)  # (batch, seq_len)
        seq_lengths = batch["seq_lengths"].to(device)  # (batch,)
        
        # Forward pass
        if use_ctc:
            # CTC loss expects (seq_len, batch, vocab_size)
            outputs = model(sequences, mask=masks)  # (seq_len, batch, vocab_size)
            
            # Prepare targets for CTC
            batch_size = sequences.size(0)
            targets = labels.unsqueeze(1)  # (batch, 1)
            target_lengths = torch.ones(batch_size, dtype=torch.long, device=device)
            input_lengths = seq_lengths
            
            # Calculate CTC loss
            log_probs = torch.log_softmax(outputs, dim=2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            
            # Decode for accuracy (simple greedy decoding)
            predictions = torch.argmax(outputs, dim=2)  # (seq_len, batch)
            predictions = predictions.transpose(0, 1)  # (batch, seq_len)
            # Get most common prediction (simple decoding)
            pred_labels = torch.mode(predictions, dim=1)[0]
            correct += (pred_labels == labels).sum().item()
        
        else:
            # Cross-entropy loss
            outputs = model(sequences, mask=masks)  # (batch, seq_len, vocab_size)
            
            # Use mean pooling over sequence for classification
            # Apply mask
            mask_expanded = (~masks).unsqueeze(2).float()  # (batch, seq_len, 1)
            pooled_outputs = (outputs * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
            
            loss = nn.CrossEntropyLoss()(pooled_outputs, labels)
            
            # Calculate accuracy
            predictions = torch.argmax(pooled_outputs, dim=1)
            correct += (predictions == labels).sum().item()
        
        total += labels.size(0)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Update metrics
        total_loss += loss.item()
        current_loss = total_loss / (batch_idx + 1)
        current_acc = correct / total
        
        pbar.set_postfix({
            "loss": f"{current_loss:.4f}",
            "acc": f"{current_acc:.4f}"
        })
        
        # Log to tensorboard
        if writer is not None:
            global_step = epoch * len(dataloader) + batch_idx
            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/accuracy", correct / total, global_step)
    
    avg_loss = total_loss / len(dataloader)
    avg_acc = correct / total
    
    return {"loss": avg_loss, "accuracy": avg_acc}


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_ctc: bool = True,
    epoch: int = 0,
    writer: Optional[SummaryWriter] = None
) -> Dict[str, float]:
    """Validate model"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Validation {epoch}"):
            sequences = batch["sequences"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)
            seq_lengths = batch["seq_lengths"].to(device)
            
            # Forward pass
            if use_ctc:
                outputs = model(sequences, mask=masks)
                
                batch_size = sequences.size(0)
                targets = labels.unsqueeze(1)
                target_lengths = torch.ones(batch_size, dtype=torch.long, device=device)
                input_lengths = seq_lengths
                
                log_probs = torch.log_softmax(outputs, dim=2)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                
                predictions = torch.argmax(outputs, dim=2)
                predictions = predictions.transpose(0, 1)
                pred_labels = torch.mode(predictions, dim=1)[0]
                correct += (pred_labels == labels).sum().item()
            
            else:
                outputs = model(sequences, mask=masks)
                
                mask_expanded = (~masks).unsqueeze(2).float()
                pooled_outputs = (outputs * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
                
                loss = nn.CrossEntropyLoss()(pooled_outputs, labels)
                
                predictions = torch.argmax(pooled_outputs, dim=1)
                correct += (predictions == labels).sum().item()
            
            total += labels.size(0)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    avg_acc = correct / total
    
    return {"loss": avg_loss, "accuracy": avg_acc}


def main():
    parser = argparse.ArgumentParser(description="Train Sign Language Recognition Model")
    parser.add_argument("--data_root", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Checkpoint directory")
    parser.add_argument("--vocab_path", type=str, default=None, help="Vocabulary file path")
    parser.add_argument("--mode", type=str, default="video", choices=["video", "sequence"], help="Dataset mode")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--sequence_length", type=int, default=30, help="Sequence length")
    parser.add_argument("--feature_dim", type=int, default=126, help="Feature dimension (21*3*2 for two hands)")
    parser.add_argument("--d_model", type=int, default=256, help="Model dimension")
    parser.add_argument("--nhead", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--num_layers", type=int, default=6, help="Number of encoder layers")
    parser.add_argument("--dim_feedforward", type=int, default=1024, help="Feedforward dimension")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability")
    parser.add_argument("--use_ctc", action="store_true", help="Use CTC loss (default: CrossEntropy)")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--log_dir", type=str, default="./logs", help="TensorBoard log directory")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    
    args = parser.parse_args()
    
    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Build or load vocabulary
    if args.vocab_path and Path(args.vocab_path).exists():
        vocabulary = VocabularyBuilder.load(args.vocab_path)
    else:
        vocabulary = VocabularyBuilder.build_from_dataset(args.data_root, mode=args.mode)
        vocab_path = checkpoint_dir / "vocabulary.json"
        VocabularyBuilder.save(vocabulary, vocab_path)
        print(f"Vocabulary saved to {vocab_path}")
    
    vocab_size = len(vocabulary)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {vocabulary}")
    
    # Create datasets (vocabulary auto-built if not provided)
    print("\n" + "="*60)
    print("INITIALIZING DATASET")
    print("="*60)
    train_dataset = SignLanguageDataset(
        data_root=args.data_root,
        vocabulary=vocabulary,  # Will use auto-built vocabulary if None
        sequence_length=args.sequence_length,
        mode=args.mode,
        augment=True,
        auto_build_vocab=False  # Already built above
    )
    
    total_videos = train_dataset.get_video_count()
    print(f"\nTotal videos to process: {total_videos}")
    print(f"This may take a while on first run (extracting features)...")
    print("="*60 + "\n")
    
    # Split into train/val (80/20)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    print(f"Train samples: {train_size}, Validation samples: {val_size}\n")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Create model
    model = TransformerEncoder(
        input_dim=args.feature_dim,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        vocab_size=vocab_size,
        max_seq_len=args.sequence_length,
        use_ctc=args.use_ctc
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create criterion
    if args.use_ctc:
        criterion = CTCLossWithPadding(blank=0, reduction='mean')
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Create optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_acc = 0.0
    
    if args.resume and Path(args.resume).exists():
        checkpoint = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        print(f"Resumed from epoch {start_epoch}")
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir)
    
    # Training loop
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    for epoch in range(start_epoch, args.epochs):
        print("\n" + "="*60)
        print(f"EPOCH {epoch+1}/{args.epochs}")
        print("="*60)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_ctc=args.use_ctc, epoch=epoch, writer=writer
        )
        train_losses.append(train_metrics["loss"])
        train_accs.append(train_metrics["accuracy"])
        
        # Validate
        val_metrics = validate(
            model, val_loader, criterion, device,
            use_ctc=args.use_ctc, epoch=epoch, writer=writer
        )
        val_losses.append(val_metrics["loss"])
        val_accs.append(val_metrics["accuracy"])
        
        # Learning rate scheduler
        scheduler.step(val_metrics["loss"])
        
        # Save checkpoint
        is_best = val_metrics["accuracy"] > best_val_acc
        if is_best:
            best_val_acc = val_metrics["accuracy"]
        
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch,
            train_metrics,
            val_metrics,
            best_val_acc=best_val_acc,
            vocabulary=vocabulary
        )
        
        if is_best:
            best_path = checkpoint_dir / "best_model.pth"
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                train_metrics,
                val_metrics,
                best_val_acc=best_val_acc,
                vocabulary=vocabulary
            )
            print(f"Saved best model with val_acc: {best_val_acc:.4f}")
        
        print(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
    
    writer.close()
    print("\nTraining completed!")


if __name__ == "__main__":
    main()

