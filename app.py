"""
Real-time Sign Language Recognition Application
Webcam → YOLO → Transformer Pipeline
"""

import cv2
import numpy as np
import torch
import argparse
import sys
from pathlib import Path
from typing import Optional
from collections import deque
import json
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.yolo import HybridDetector
from src.feature_extractor import MultiHandFeatureExtractor, SequenceBuffer
from src.inference import SignLanguageRecognizer
from src.dataset import VocabularyBuilder


class RealTimeCSLRApp:
    """Real-time Continuous Sign Language Recognition Application"""
    
    def __init__(
        self,
        model_path: str,
        vocabulary: Optional[dict] = None,
        vocab_path: Optional[str] = None,
        camera_id: int = 0,
        device: str = "auto",
        sequence_length: int = 30,
        feature_dim: int = 126,
        use_ctc: bool = True,
        fps_limit: int = 30,
        smoothing_window: int = 5,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize real-time CSLR app
        
        Args:
            model_path: Path to trained model checkpoint
            vocabulary: Vocabulary dictionary (if None, will load from vocab_path)
            vocab_path: Path to vocabulary JSON file
            camera_id: Camera device ID
            device: Device for inference ('auto', 'cpu', 'cuda')
            sequence_length: Sequence length for inference
            feature_dim: Feature dimension (21*3*2 for two hands)
            use_ctc: Whether model uses CTC loss
            fps_limit: Maximum FPS (0 for unlimited)
            smoothing_window: Smoothing window size
            confidence_threshold: Confidence threshold for predictions
        """
        self.camera_id = camera_id
        self.device = device
        self.fps_limit = fps_limit
        self.confidence_threshold = confidence_threshold
        
        # Load vocabulary
        if vocabulary is None:
            if vocab_path and Path(vocab_path).exists():
                vocabulary = VocabularyBuilder.load(vocab_path)
            else:
                # Try to load from checkpoint
                checkpoint = torch.load(model_path, map_location='cpu')
                if 'vocabulary' in checkpoint:
                    vocabulary = checkpoint['vocabulary']
                else:
                    raise ValueError("Vocabulary not found. Provide vocab_path or vocabulary dict.")
        
        self.vocabulary = vocabulary
        
        # Initialize detector
        print("Initializing hand detector...")
        self.detector = HybridDetector(
            yolo_model="yolov8n",
            use_mediapipe=True,
            device=device
        )
        
        # Initialize feature extractor
        self.feature_extractor = MultiHandFeatureExtractor(
            feature_dim_per_hand=63,
            combine_method="concat"
        )
        
        # Initialize recognizer
        print("Loading model...")
        self.recognizer = SignLanguageRecognizer(
            model_path=model_path,
            vocabulary=vocabulary,
            device=device,
            use_ctc=use_ctc,
            sequence_length=sequence_length,
            feature_dim=feature_dim,
            smoothing_window=smoothing_window,
            confidence_threshold=confidence_threshold
        )
        
        # Initialize camera
        self.cap = None
        self.frame_count = 0
        self.fps_buffer = deque(maxlen=30)
        self.last_time = time.time()
        
        # Recognition history for display
        self.recognition_history = deque(maxlen=10)
        self.current_prediction = "<blank>"
        self.current_confidence = 0.0
        
        # Motion-based segmentation
        self.motion_threshold = 0.01
        self.last_features = None
        
        print("Initialization complete!")
    
    def initialize_camera(self):
        """Initialize camera"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print(f"Camera initialized: {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
    
    def detect_motion(self, features: np.ndarray) -> bool:
        """Detect if hand motion is significant"""
        if self.last_features is None:
            self.last_features = features
            return False
        
        # Calculate motion as L2 distance
        motion = np.linalg.norm(features - self.last_features)
        self.last_features = features
        
        return motion > self.motion_threshold
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame
        
        Returns:
            (predicted_label, confidence, annotated_frame)
        """
        # Detect hands
        detections = self.detector.detect(frame)
        hands = detections.get("hands", [])
        
        # Extract features
        if len(hands) > 0:
            features = self.feature_extractor.extract(hands)
            
            # Check for motion
            has_motion = self.detect_motion(features)
            
            if has_motion:
                # Predict
                label, confidence = self.recognizer.predict_frame(features, use_smoothing=True)
                
                # Filter low confidence predictions
                if confidence >= self.confidence_threshold and label != "<blank>":
                    self.current_prediction = label
                    self.current_confidence = confidence
                    
                    # Add to history
                    if len(self.recognition_history) == 0 or self.recognition_history[-1] != label:
                        self.recognition_history.append(label)
        else:
            # No hands detected
            label = "<blank>"
            confidence = 0.0
        
        # Annotate frame
        annotated_frame = self.annotate_frame(frame, hands)
        
        return label, confidence, annotated_frame
    
    def annotate_frame(self, frame: np.ndarray, hands: list) -> np.ndarray:
        """Annotate frame with predictions and hand landmarks"""
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # Draw hand landmarks if available
        if len(hands) > 0 and hasattr(self.detector, 'mediapipe'):
            annotated = self.detector.mediapipe.draw_landmarks(annotated)
        
        # Draw prediction
        text = f"Prediction: {self.current_prediction}"
        confidence_text = f"Confidence: {self.current_confidence:.2f}"
        
        # Background for text
        cv2.rectangle(annotated, (10, 10), (400, 80), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (400, 80), (255, 255, 255), 2)
        
        # Draw text
        cv2.putText(annotated, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                   1.0, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated, confidence_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw recognition history
        history_text = "History: " + " → ".join(list(self.recognition_history)[-5:])
        cv2.putText(annotated, history_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw FPS
        if len(self.fps_buffer) > 0:
            fps = np.mean(self.fps_buffer)
            fps_text = f"FPS: {fps:.1f}"
            cv2.putText(annotated, fps_text, (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 255), 2, cv2.LINE_AA)
        
        return annotated
    
    def run(self):
        """Run real-time recognition"""
        self.initialize_camera()
        
        print("Starting real-time recognition...")
        print("Press 'q' to quit, 'r' to reset buffer")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # FPS limiting
                current_time = time.time()
                elapsed = current_time - self.last_time
                if self.fps_limit > 0 and elapsed < 1.0 / self.fps_limit:
                    continue
                
                # Process frame
                label, confidence, annotated_frame = self.process_frame(frame)
                
                # Calculate FPS
                fps = 1.0 / (time.time() - self.last_time) if elapsed > 0 else 0
                self.fps_buffer.append(fps)
                self.last_time = time.time()
                
                # Display frame
                cv2.imshow("Sign Language Recognition", annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.recognizer.reset()
                    self.recognition_history.clear()
                    self.current_prediction = "<blank>"
                    self.current_confidence = 0.0
                    print("Buffer reset")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup complete")


def main():
    parser = argparse.ArgumentParser(description="Real-time Sign Language Recognition")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--vocab_path", type=str, default=None, help="Path to vocabulary JSON file")
    parser.add_argument("--camera_id", type=int, default=0, help="Camera device ID")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--sequence_length", type=int, default=30, help="Sequence length")
    parser.add_argument("--feature_dim", type=int, default=126, help="Feature dimension")
    parser.add_argument("--use_ctc", action="store_true", help="Use CTC loss")
    parser.add_argument("--fps_limit", type=int, default=30, help="Maximum FPS (0 for unlimited)")
    parser.add_argument("--smoothing_window", type=int, default=5, help="Smoothing window size")
    parser.add_argument("--confidence_threshold", type=float, default=0.5, help="Confidence threshold")
    
    args = parser.parse_args()
    
    # Create app
    app = RealTimeCSLRApp(
        model_path=args.model_path,
        vocab_path=args.vocab_path,
        camera_id=args.camera_id,
        device=args.device,
        sequence_length=args.sequence_length,
        feature_dim=args.feature_dim,
        use_ctc=args.use_ctc,
        fps_limit=args.fps_limit,
        smoothing_window=args.smoothing_window,
        confidence_threshold=args.confidence_threshold
    )
    
    # Run app
    app.run()


if __name__ == "__main__":
    main()

