"""
Feature Extractor for Sign Language Recognition
Extracts normalized feature vectors from hand keypoints
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Union
from collections import deque
import torch


class HandFeatureExtractor:
    """Extract and normalize hand keypoint features"""
    
    def __init__(
        self,
        num_keypoints: int = 21,
        feature_dim: int = 63,  # 21 * 3 (x, y, z)
        normalize: bool = True,
        normalize_method: str = "relative"  # "relative" or "absolute"
    ):
        """
        Args:
            num_keypoints: Number of hand keypoints (21 for MediaPipe)
            feature_dim: Output feature dimension
            normalize: Whether to normalize features
            normalize_method: "relative" (wrist-centered) or "absolute" (bbox-normalized)
        """
        self.num_keypoints = num_keypoints
        self.feature_dim = feature_dim
        self.normalize = normalize
        self.normalize_method = normalize_method
        
    def extract_from_landmarks(
        self,
        landmarks: List[List[float]],
        bbox: Optional[List[float]] = None
    ) -> np.ndarray:
        """
        Extract features from hand landmarks
        
        Args:
            landmarks: List of 21 keypoints, each [x, y, z] normalized [0, 1]
            bbox: Optional bounding box [x1, y1, x2, y2] for normalization
        
        Returns:
            Feature vector of shape (feature_dim,)
        """
        if len(landmarks) != self.num_keypoints:
            raise ValueError(f"Expected {self.num_keypoints} keypoints, got {len(landmarks)}")
        
        # Flatten landmarks to [x1, y1, z1, x2, y2, z2, ...]
        features = np.array(landmarks).flatten()
        
        if self.normalize:
            if self.normalize_method == "relative":
                # Normalize relative to wrist (index 0)
                wrist = np.array(landmarks[0])
                features = features.reshape(self.num_keypoints, 3)
                features = features - wrist  # Center on wrist
                
                # Normalize by scale (distance from wrist to middle finger MCP)
                if self.num_keypoints >= 9:
                    scale = np.linalg.norm(features[9])  # MCP of middle finger
                    if scale > 1e-6:
                        features = features / scale
                
                features = features.flatten()
            
            elif self.normalize_method == "absolute":
                # Normalize by bounding box
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    width = max(x2 - x1, 1.0)
                    height = max(y2 - y1, 1.0)
                    scale = max(width, height)
                    
                    features = features.reshape(self.num_keypoints, 3)
                    features[:, 0] = features[:, 0] / scale  # Normalize x
                    features[:, 1] = features[:, 1] / scale  # Normalize y
                    # z is already normalized
                    features = features.flatten()
            
            # Clip values to reasonable range
            features = np.clip(features, -2.0, 2.0)
        
        # Ensure correct dimension
        if len(features) != self.feature_dim:
            # Pad or truncate if necessary
            if len(features) < self.feature_dim:
                features = np.pad(features, (0, self.feature_dim - len(features)))
            else:
                features = features[:self.feature_dim]
        
        return features.astype(np.float32)
    
    def extract_from_detection(
        self,
        detection: Dict,
        frame_shape: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Extract features from detection dictionary
        
        Args:
            detection: Detection dict with 'landmarks' and optionally 'bbox'
            frame_shape: Optional (height, width) for bbox normalization
        
        Returns:
            Feature vector
        """
        landmarks = detection.get("landmarks", [])
        bbox = detection.get("bbox", None)
        
        if bbox is not None and frame_shape is not None:
            h, w = frame_shape
            # Convert bbox from pixel to normalized if needed
            x1, y1, x2, y2 = bbox
            if x1 > 1.0 or y1 > 1.0:  # Assume pixel coordinates
                bbox = [x1 / w, y1 / h, x2 / w, y2 / h]
        
        return self.extract_from_landmarks(landmarks, bbox)


class SequenceBuffer:
    """Buffer for maintaining a sliding window of feature sequences"""
    
    def __init__(
        self,
        max_length: int = 60,
        feature_dim: int = 63,
        sequence_length: int = 30
    ):
        """
        Args:
            max_length: Maximum buffer size
            feature_dim: Feature dimension
            sequence_length: Desired sequence length for inference
        """
        self.max_length = max_length
        self.feature_dim = feature_dim
        self.sequence_length = sequence_length
        self.buffer = deque(maxlen=max_length)
        self.reset()
    
    def reset(self):
        """Reset buffer"""
        self.buffer.clear()
    
    def append(self, features: np.ndarray):
        """Append features to buffer"""
        if features.shape[0] != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {features.shape[0]}")
        self.buffer.append(features.copy())
    
    def get_sequence(self, length: Optional[int] = None) -> np.ndarray:
        """
        Get sequence from buffer
        
        Args:
            length: Desired sequence length (default: self.sequence_length)
        
        Returns:
            Sequence array of shape (length, feature_dim)
        """
        if length is None:
            length = self.sequence_length
        
        if len(self.buffer) == 0:
            # Return zeros if buffer is empty
            return np.zeros((length, self.feature_dim), dtype=np.float32)
        
        # Get last 'length' frames
        sequence = list(self.buffer)[-length:]
        
        # Pad or truncate to desired length
        if len(sequence) < length:
            # Pad with last frame
            padding = [sequence[-1]] * (length - len(sequence))
            sequence = padding + sequence
        elif len(sequence) > length:
            # Truncate
            sequence = sequence[-length:]
        
        return np.array(sequence, dtype=np.float32)
    
    def is_ready(self, min_length: Optional[int] = None) -> bool:
        """Check if buffer has enough frames"""
        if min_length is None:
            min_length = self.sequence_length
        return len(self.buffer) >= min_length
    
    def __len__(self):
        return len(self.buffer)


class MultiHandFeatureExtractor:
    """Extract features from multiple hands (left + right)"""
    
    def __init__(
        self,
        feature_dim_per_hand: int = 63,
        combine_method: str = "concat"  # "concat", "average", or "max"
    ):
        """
        Args:
            feature_dim_per_hand: Feature dimension per hand
            combine_method: How to combine left and right hand features
        """
        self.feature_dim_per_hand = feature_dim_per_hand
        self.combine_method = combine_method
        
        self.extractor = HandFeatureExtractor(
            num_keypoints=21,
            feature_dim=feature_dim_per_hand
        )
        
        if combine_method == "concat":
            self.output_dim = feature_dim_per_hand * 2
        else:
            self.output_dim = feature_dim_per_hand
    
    def extract(self, detections: List[Dict]) -> np.ndarray:
        """
        Extract combined features from multiple hand detections
        
        Args:
            detections: List of hand detections, each with 'landmarks' and 'handedness'
        
        Returns:
            Combined feature vector
        """
        left_hand = None
        right_hand = None
        
        # Find left and right hands
        for detection in detections:
            handedness = detection.get("handedness", "Unknown")
            if handedness == "Left":
                left_hand = detection
            elif handedness == "Right":
                right_hand = detection
        
        # Extract features for each hand
        left_features = None
        right_features = None
        
        if left_hand:
            left_features = self.extractor.extract_from_detection(left_hand)
        else:
            left_features = np.zeros(self.feature_dim_per_hand, dtype=np.float32)
        
        if right_hand:
            right_features = self.extractor.extract_from_detection(right_hand)
        else:
            right_features = np.zeros(self.feature_dim_per_hand, dtype=np.float32)
        
        # Combine features
        if self.combine_method == "concat":
            combined = np.concatenate([left_features, right_features])
        elif self.combine_method == "average":
            combined = (left_features + right_features) / 2.0
        elif self.combine_method == "max":
            combined = np.maximum(left_features, right_features)
        else:
            raise ValueError(f"Unknown combine_method: {self.combine_method}")
        
        return combined.astype(np.float32)
    
    @property
    def feature_dim(self) -> int:
        """Get output feature dimension"""
        return self.output_dim

