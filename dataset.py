"""
Dataset Loader for Sign Language Recognition
Supports video-based and sequence-based datasets
"""

import os
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import json
from collections import defaultdict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.yolo import MediaPipeHandDetector, HybridDetector
from src.feature_extractor import HandFeatureExtractor, MultiHandFeatureExtractor, SequenceBuffer


class SignLanguageDataset(Dataset):
    """Dataset for sign language recognition"""
    
    def __init__(
        self,
        data_root: str,
        vocabulary: Optional[Dict[str, int]] = None,
        sequence_length: int = 30,
        feature_extractor: Optional[MultiHandFeatureExtractor] = None,
        detector: Optional[HybridDetector] = None,
        mode: str = "video",  # "video" or "sequence"
        augment: bool = False,
        cache_features: bool = True,
        auto_build_vocab: bool = True
    ):
        """
        Args:
            data_root: Root directory of dataset
            vocabulary: Dictionary mapping labels to token indices (auto-built if None)
            sequence_length: Desired sequence length
            feature_extractor: Feature extractor instance
            detector: Hand detector instance
            mode: "video" (process videos) or "sequence" (load pre-computed sequences)
            augment: Whether to apply data augmentation
            cache_features: Whether to cache extracted features
            auto_build_vocab: Whether to auto-build vocabulary if not provided
        """
        self.data_root = Path(data_root)
        self.sequence_length = sequence_length
        self.mode = mode
        self.augment = augment
        self.cache_features = cache_features
        
        # Auto-build vocabulary if not provided
        if vocabulary is None and auto_build_vocab:
            print("Vocabulary not provided. Auto-building from dataset...")
            vocabulary = VocabularyBuilder.build_from_dataset(str(data_root), mode=mode)
            print(f"Auto-built vocabulary: {vocabulary}")
        elif vocabulary is None:
            raise ValueError("Vocabulary must be provided if auto_build_vocab=False")
        
        self.vocabulary = vocabulary
        
        # Initialize feature extractor
        if feature_extractor is None:
            self.feature_extractor = MultiHandFeatureExtractor(
                feature_dim_per_hand=63,
                combine_method="concat"
            )
        else:
            self.feature_extractor = feature_extractor
        
        # Initialize detector
        if detector is None and mode == "video":
            self.detector = HybridDetector(
                yolo_model="yolov8n",
                use_mediapipe=True,
                device="auto"
            )
        else:
            self.detector = detector
        
        # Load dataset samples
        self.samples = self._load_samples()
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in dataset directory: {data_root}")
        
        print(f"Loaded {len(self.samples)} samples from {len(set(s['label'] for s in self.samples))} classes")
        
        # Cache directory
        self.cache_dir = self.data_root / ".cache"
        if self.cache_features:
            self.cache_dir.mkdir(exist_ok=True)
    
    def _load_samples(self) -> List[Dict]:
        """Load dataset samples"""
        samples = []
        
        if self.mode == "video":
            # Load video files
            print(f"Scanning dataset directory: {self.data_root}")
            
            for label_dir in sorted(self.data_root.iterdir()):
                if not label_dir.is_dir() or label_dir.name.startswith('.'):
                    continue
                
                label = label_dir.name
                if label not in self.vocabulary:
                    print(f"Warning: Label '{label}' not in vocabulary, skipping")
                    continue
                
                label_idx = self.vocabulary[label]
                
                # Find video files (support multiple formats)
                video_extensions = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.flv", "*.wmv", "*.webm"]
                video_files = []
                for ext in video_extensions:
                    video_files.extend(label_dir.glob(ext))
                    video_files.extend(label_dir.glob(ext.upper()))  # Also check uppercase
                
                if len(video_files) == 0:
                    print(f"Warning: No video files found in folder '{label}'")
                    continue
                
                for video_file in sorted(video_files):
                    samples.append({
                        "path": str(video_file),
                        "label": label,
                        "label_idx": label_idx,
                        "type": "video"
                    })
                
                print(f"  ✓ '{label}': {len(video_files)} video(s)")
        
        elif self.mode == "sequence":
            # Load pre-computed sequences
            for sample_dir in self.data_root.iterdir():
                if not sample_dir.is_dir() or sample_dir.name.startswith('.'):
                    continue
                
                seq_file = sample_dir / "seq.npy"
                label_file = sample_dir / "label.txt"
                
                if seq_file.exists() and label_file.exists():
                    with open(label_file, 'r') as f:
                        label = f.read().strip()
                    
                    if label not in self.vocabulary:
                        print(f"Warning: Label '{label}' not in vocabulary, skipping")
                        continue
                    
                    label_idx = self.vocabulary[label]
                    
                    samples.append({
                        "seq_path": str(seq_file),
                        "label": label,
                        "label_idx": label_idx,
                        "type": "sequence"
                    })
        
        return samples
    
    def _process_video(self, video_path: str) -> np.ndarray:
        """Process video and extract feature sequence"""
        # Check cache first
        cache_path = self.cache_dir / f"{Path(video_path).stem}.npy"
        if self.cache_features and cache_path.exists():
            return np.load(cache_path)
        
        # Process video
        print(f"  Processing: {Path(video_path).name}...", end=" ", flush=True)
        cap = cv2.VideoCapture(video_path)
        features_list = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect hands
            detections = self.detector.detect(frame)
            hands = detections.get("hands", [])
            
            if len(hands) > 0:
                # Extract features
                features = self.feature_extractor.extract(hands)
                features_list.append(features)
        
        cap.release()
        
        if len(features_list) == 0:
            # Return zeros if no hands detected
            feature_dim = self.feature_extractor.feature_dim
            features_list = [np.zeros(feature_dim, dtype=np.float32)] * self.sequence_length
            print(f"[{frame_count} frames, 0 hands detected - using zeros]", flush=True)
        else:
            print(f"[{frame_count} frames, {len(features_list)} hand detections]", flush=True)
        
        # Convert to sequence
        sequence = np.array(features_list, dtype=np.float32)
        
        # Cache if enabled
        if self.cache_features:
            np.save(cache_path, sequence)
        
        return sequence
    
    def _load_sequence(self, seq_path: str) -> np.ndarray:
        """Load pre-computed sequence"""
        sequence = np.load(seq_path)
        return sequence.astype(np.float32)
    
    def _prepare_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """Prepare sequence with padding/truncation"""
        seq_len, feature_dim = sequence.shape
        
        if seq_len < self.sequence_length:
            # Pad with last frame
            padding = np.repeat(sequence[-1:], self.sequence_length - seq_len, axis=0)
            sequence = np.concatenate([sequence, padding], axis=0)
        elif seq_len > self.sequence_length:
            # Truncate or sample
            if self.augment:
                # Random crop
                start_idx = np.random.randint(0, seq_len - self.sequence_length + 1)
                sequence = sequence[start_idx:start_idx + self.sequence_length]
            else:
                # Uniform sampling
                indices = np.linspace(0, seq_len - 1, self.sequence_length, dtype=int)
                sequence = sequence[indices]
        
        return sequence[:self.sequence_length]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample"""
        sample = self.samples[idx]
        
        if sample["type"] == "video":
            sequence = self._process_video(sample["path"])
        else:
            sequence = self._load_sequence(sample["seq_path"])
        
        # Prepare sequence
        sequence = self._prepare_sequence(sequence)
        
        # Convert to tensor
        sequence_tensor = torch.from_numpy(sequence).float()  # (seq_len, feature_dim)
        
        # Create label
        label_idx = sample["label_idx"]
        label_tensor = torch.tensor(label_idx, dtype=torch.long)
        
        return {
            "sequence": sequence_tensor,
            "label": label_tensor,
            "label_str": sample["label"]
        }
    
    def get_video_count(self) -> int:
        """Get total number of videos to process"""
        return len([s for s in self.samples if s["type"] == "video"])


class VocabularyBuilder:
    """Build vocabulary from dataset"""
    
    @staticmethod
    def build_from_dataset(data_root: str, mode: str = "video") -> Dict[str, int]:
        """
        Build vocabulary from dataset directory
        
        Args:
            data_root: Root directory of dataset
            mode: "video" (use folder names) or "sequence" (read label.txt files)
        
        Returns:
            Dictionary mapping labels to indices
        """
        data_root = Path(data_root)
        vocabulary = {}
        
        if mode == "video":
            # Use folder names as labels
            labels = sorted([d.name for d in data_root.iterdir() 
                           if d.is_dir() and not d.name.startswith('.')])
        
        elif mode == "sequence":
            # Read label.txt files
            labels = set()
            for sample_dir in data_root.iterdir():
                if not sample_dir.is_dir() or sample_dir.name.startswith('.'):
                    continue
                
                label_file = sample_dir / "label.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        label = f.read().strip()
                        labels.add(label)
            
            labels = sorted(list(labels))
        
        # Add blank token for CTC
        vocabulary["<blank>"] = 0
        vocabulary["<unk>"] = 1
        
        # Add labels starting from index 2
        for idx, label in enumerate(labels, start=2):
            vocabulary[label] = idx
        
        return vocabulary
    
    @staticmethod
    def save(vocabulary: Dict[str, int], path: str):
        """Save vocabulary to file"""
        with open(path, 'w') as f:
            json.dump(vocabulary, f, indent=2)
    
    @staticmethod
    def load(path: str) -> Dict[str, int]:
        """Load vocabulary from file"""
        with open(path, 'r') as f:
            vocabulary = json.load(f)
        return vocabulary


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for batching sequences
    
    Args:
        batch: List of samples
    
    Returns:
        Batched tensors with padding masks
    """
    sequences = [item["sequence"] for item in batch]
    labels = [item["label"] for item in batch]
    label_strs = [item["label_str"] for item in batch]
    
    # Get sequence lengths
    seq_lengths = torch.tensor([seq.shape[0] for seq in sequences], dtype=torch.long)
    max_length = seq_lengths.max().item()
    
    # Pad sequences
    padded_sequences = []
    masks = []
    
    for seq in sequences:
        seq_len = seq.shape[0]
        if seq_len < max_length:
            padding = torch.zeros(max_length - seq_len, seq.shape[1])
            padded_seq = torch.cat([seq, padding], dim=0)
            mask = torch.cat([torch.zeros(seq_len, dtype=torch.bool),
                            torch.ones(max_length - seq_len, dtype=torch.bool)])
        else:
            padded_seq = seq
            mask = torch.zeros(max_length, dtype=torch.bool)
        
        padded_sequences.append(padded_seq)
        masks.append(mask)
    
    # Stack tensors
    sequences_tensor = torch.stack(padded_sequences, dim=0)  # (batch, seq_len, feature_dim)
    labels_tensor = torch.stack(labels, dim=0)  # (batch,)
    masks_tensor = torch.stack(masks, dim=0)  # (batch, seq_len)
    
    return {
        "sequences": sequences_tensor,
        "labels": labels_tensor,
        "masks": masks_tensor,
        "seq_lengths": seq_lengths,
        "label_strs": label_strs
    }

