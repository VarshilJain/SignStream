"""
Dataset Collection Script for Sign Language Recognition
Captures hand videos from webcam and saves them with labels
"""

import cv2
import numpy as np
import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.yolo import HybridDetector


class DataCollector:
    """Collect sign language data from webcam"""
    
    def __init__(
        self,
        output_dir: str = "./dataset",
        camera_id: int = 0,
        fps: int = 30,
        device: str = "auto"
    ):
        """
        Initialize data collector
        
        Args:
            output_dir: Output directory for collected data
            camera_id: Camera device ID
            fps: Frames per second for recording
            device: Device for detection
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        self.fps = fps
        self.device = device
        
        # Initialize detector
        print("Initializing hand detector...")
        self.detector = HybridDetector(
            yolo_model="yolov8n",
            use_mediapipe=True,
            device=device
        )
        
        # Video writer
        self.video_writer = None
        self.recording = False
        self.current_label = None
        self.current_video_path = None
        
        # Frame buffer
        self.frame_buffer = []
        self.max_buffer_size = fps * 10  # 10 seconds buffer
        
        print("Data collector initialized!")
    
    def initialize_camera(self):
        """Initialize camera"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        # Get actual dimensions
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Camera initialized: {width}x{height} @ {self.fps} FPS")
        return width, height
    
    def start_recording(self, label: str):
        """Start recording with label"""
        if self.recording:
            print("Already recording! Stop current recording first.")
            return
        
        self.current_label = label
        
        # Create label directory
        label_dir = self.output_dir / label
        label_dir.mkdir(exist_ok=True)
        
        # Create video file path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_filename = f"{label}_{timestamp}.mp4"
        self.current_video_path = label_dir / video_filename
        
        # Initialize video writer
        width, height = self.initialize_camera()
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            str(self.current_video_path),
            fourcc,
            self.fps,
            (width, height)
        )
        
        self.recording = True
        self.frame_buffer = []
        
        print(f"Started recording: {label} → {video_filename}")
    
    def stop_recording(self):
        """Stop recording and save video"""
        if not self.recording:
            print("Not recording!")
            return
        
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        
        self.recording = False
        
        if self.current_video_path and self.current_video_path.exists():
            file_size = self.current_video_path.stat().st_size / (1024 * 1024)  # MB
            print(f"Recording saved: {self.current_video_path.name} ({file_size:.2f} MB)")
        
        self.current_label = None
        self.current_video_path = None
        self.frame_buffer = []
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process frame and add annotations"""
        annotated = frame.copy()
        h, w = frame.shape[:2]
        
        # Detect hands
        detections = self.detector.detect(frame)
        hands = detections.get("hands", [])
        
        # Draw hand landmarks if available
        if len(hands) > 0 and hasattr(self.detector, 'mediapipe'):
            annotated = self.detector.mediapipe.draw_landmarks(annotated)
        
        # Draw recording status
        if self.recording:
            # Red border
            cv2.rectangle(annotated, (0, 0), (w, h), (0, 0, 255), 5)
            
            # Recording text
            status_text = f"RECORDING: {self.current_label}"
            cv2.putText(annotated, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                       1.2, (0, 0, 255), 3, cv2.LINE_AA)
            
            # Frame count
            frame_count_text = f"Frames: {len(self.frame_buffer)}"
            cv2.putText(annotated, frame_count_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            # Green border
            cv2.rectangle(annotated, (0, 0), (w, h), (0, 255, 0), 3)
            
            # Status text
            status_text = "READY - Press SPACE to start/stop recording"
            cv2.putText(annotated, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (0, 255, 0), 2, cv2.LINE_AA)
            
            if self.current_label:
                label_text = f"Label: {self.current_label}"
                cv2.putText(annotated, label_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Instructions
        instructions = [
            "SPACE: Start/Stop recording",
            "q: Quit",
            "r: Reset label"
        ]
        
        y_offset = h - 80
        for i, instruction in enumerate(instructions):
            cv2.putText(annotated, instruction, (10, y_offset + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Record frame if recording
        if self.recording and self.video_writer is not None:
            self.video_writer.write(frame)
            self.frame_buffer.append(frame)
            
            # Limit buffer size
            if len(self.frame_buffer) > self.max_buffer_size:
                self.frame_buffer.pop(0)
        
        return annotated
    
    def run(self, label: str):
        """Run data collection"""
        self.current_label = label
        width, height = self.initialize_camera()
        
        print(f"\nData Collection Started")
        print(f"Label: {label}")
        print(f"Output: {self.output_dir / label}")
        print(f"\nControls:")
        print(f"  SPACE: Start/Stop recording")
        print(f"  q: Quit")
        print(f"  r: Reset label")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break
                
                # Process frame
                annotated_frame = self.process_frame(frame)
                
                # Display frame
                cv2.imshow("Data Collection", annotated_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord(' '):  # SPACE
                    if self.recording:
                        self.stop_recording()
                    else:
                        self.start_recording(self.current_label)
                elif key == ord('r'):
                    # Reset label
                    if not self.recording:
                        new_label = input("\nEnter new label (or press Enter to keep current): ").strip()
                        if new_label:
                            self.current_label = new_label
                            print(f"Label changed to: {self.current_label}")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            if self.recording:
                self.stop_recording()
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.video_writer is not None:
            self.video_writer.release()
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup complete")


def main():
    parser = argparse.ArgumentParser(description="Collect Sign Language Data")
    parser.add_argument("--label", type=str, required=True, help="Label for the sign (e.g., 'hello', 'thanks')")
    parser.add_argument("--output_dir", type=str, default="./dataset", help="Output directory for collected data")
    parser.add_argument("--camera_id", type=int, default=0, help="Camera device ID")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second for recording")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    
    args = parser.parse_args()
    
    # Create collector
    collector = DataCollector(
        output_dir=args.output_dir,
        camera_id=args.camera_id,
        fps=args.fps,
        device=args.device
    )
    
    # Run collector
    collector.run(args.label)


if __name__ == "__main__":
    main()

