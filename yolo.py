"""
YOLO Model Wrapper for Hand and Person Detection
Supports YOLOv8, YOLOv11, and MediaPipe Hands
"""

import cv2
import numpy as np
import torch
from typing import List, Tuple, Optional, Dict, Union
import mediapipe as mp
from pathlib import Path


class YOLODetector:
    """YOLO-based detector for hands and person"""
    
    def __init__(
        self,
        model_type: str = "yolov8n",
        model_path: Optional[str] = None,
        device: str = "auto",
        conf_threshold: float = 0.5
    ):
        """
        Initialize YOLO detector
        
        Args:
            model_type: One of 'yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x',
                       'yolov11n', 'yolov11s', 'yolov11m', 'yolov11l', 'yolov11x'
                       or 'pose' variants like 'yolov8n-pose', 'yolov11n-pose'
            model_path: Path to custom YOLO model file (.pt)
            device: 'auto', 'cpu', 'cuda', or 'mps'
            conf_threshold: Confidence threshold for detections
        """
        self.model_type = model_type
        self.conf_threshold = conf_threshold
        self.device = self._get_device(device)
        
        # Initialize YOLO model
        self.model = self._load_model(model_path)
        
        # Hand and person class IDs in COCO dataset
        self.hand_class_id = None  # Hand detection typically requires custom training
        self.person_class_id = 0   # COCO person class
        
        # Cache for MediaPipe if needed
        self.mediapipe_hands = None
        
    def _get_device(self, device: str) -> torch.device:
        """Determine the best available device"""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device)
    
    def _load_model(self, model_path: Optional[str] = None):
        """Load YOLO model"""
        try:
            from ultralytics import YOLO
            
            if model_path and Path(model_path).exists():
                model = YOLO(model_path)
            else:
                # Try to load from model_type
                if "pose" in self.model_type.lower():
                    model = YOLO(f"{self.model_type}.pt")
                else:
                    model = YOLO(f"{self.model_type}.pt")
            
            return model
        except ImportError:
            raise ImportError(
                "ultralytics not installed. Install with: pip install ultralytics"
            )
    
    def detect(
        self,
        frame: np.ndarray,
        return_keypoints: bool = True,
        return_crops: bool = False
    ) -> Dict:
        """
        Detect hands and person in frame
        
        Args:
            frame: Input BGR frame (H, W, 3)
            return_keypoints: Whether to return keypoints (if pose model)
            return_crops: Whether to return hand region crops
        
        Returns:
            Dictionary with:
                - boxes: List of bounding boxes [(x1, y1, x2, y2, conf, cls), ...]
                - keypoints: List of keypoints (if available) [(x, y, conf), ...] x21
                - crops: List of cropped hand regions (if return_crops=True)
        """
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        detections = {
            "boxes": [],
            "keypoints": [],
            "crops": []
        }
        
        for result in results:
            boxes = result.boxes
            keypoints = result.keypoints if hasattr(result, 'keypoints') else None
            
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Store detection
                detections["boxes"].append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": self.model.names[cls_id] if hasattr(self.model, 'names') else str(cls_id)
                })
                
                # Extract keypoints if available (pose model)
                if return_keypoints and keypoints is not None:
                    kpts = keypoints.xy[i].cpu().numpy() if len(keypoints.xy) > i else None
                    kpts_conf = keypoints.conf[i].cpu().numpy() if hasattr(keypoints, 'conf') and len(keypoints.conf) > i else None
                    
                    if kpts is not None:
                        detections["keypoints"].append({
                            "keypoints": kpts.tolist(),
                            "confidence": kpts_conf.tolist() if kpts_conf is not None else None
                        })
                
                # Extract crops if requested
                if return_crops:
                    crop = frame[int(y1):int(y2), int(x1):int(x2)]
                    detections["crops"].append(crop)
        
        return detections
    
    def export_onnx(self, output_path: str, input_size: Tuple[int, int] = (640, 640)):
        """Export YOLO model to ONNX format"""
        self.model.export(
            format="onnx",
            imgsz=input_size,
            simplify=True,
            opset=12
        )
        # The export creates a file in the same directory as model, rename it
        print(f"Model exported to ONNX. Check model directory for output.")


class MediaPipeHandDetector:
    """MediaPipe Hands for precise hand keypoint detection"""
    
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        """Initialize MediaPipe Hands"""
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
    def detect(self, frame: np.ndarray) -> Dict:
        """
        Detect hands and extract 21 keypoints per hand
        
        Args:
            frame: Input BGR frame
        
        Returns:
            Dictionary with:
                - hands: List of hand detections, each with:
                    - landmarks: 21 keypoints (x, y, z) normalized to [0, 1]
                    - handedness: 'Left' or 'Right'
                    - bbox: Bounding box (x1, y1, x2, y2) in pixel coordinates
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        detections = {"hands": []}
        
        if results.multi_hand_landmarks:
            h, w = frame.shape[:2]
            
            for hand_landmarks, hand_info in zip(
                results.multi_hand_landmarks,
                results.multi_handedness if results.multi_handedness else [None] * len(results.multi_hand_landmarks)
            ):
                # Extract 21 keypoints (normalized coordinates)
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.append([landmark.x, landmark.y, landmark.z])
                
                # Get handedness
                if hand_info is not None and hand_info.classification:
                    hand_label = hand_info.classification[0].label
                else:
                    hand_label = "Unknown"
                
                # Calculate bounding box from landmarks
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                # Convert to pixel coordinates
                bbox = [
                    x_min * w,
                    y_min * h,
                    x_max * w,
                    y_max * h
                ]
                
                detections["hands"].append({
                    "landmarks": landmarks,  # 21 keypoints, normalized [0, 1]
                    "handedness": hand_label,
                    "bbox": bbox
                })
        
        return detections
    
    def draw_landmarks(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        """Draw hand landmarks on frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        annotated_frame = frame.copy()
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
        
        return annotated_frame


class HybridDetector:
    """Combines YOLO for person detection and MediaPipe for hand keypoints"""
    
    def __init__(
        self,
        yolo_model: str = "yolov8n",
        use_mediapipe: bool = True,
        device: str = "auto"
    ):
        """Initialize hybrid detector"""
        self.yolo = YOLODetector(model_type=yolo_model, device=device)
        self.use_mediapipe = use_mediapipe
        
        if use_mediapipe:
            self.mediapipe = MediaPipeHandDetector(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
    
    def detect(self, frame: np.ndarray) -> Dict:
        """
        Detect person with YOLO and hands with MediaPipe
        
        Returns:
            Dictionary with person detection and hand keypoints
        """
        # Detect person with YOLO
        yolo_results = self.yolo.detect(frame, return_keypoints=False)
        
        # Detect hands with MediaPipe
        if self.use_mediapipe:
            mp_results = self.mediapipe.detect(frame)
        else:
            mp_results = {"hands": []}
        
        return {
            "person": yolo_results,
            "hands": mp_results["hands"]
        }

