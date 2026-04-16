# Continuous Sign Language Recognition (CSLR) System

A production-ready, real-time Continuous Sign Language Recognition system using YOLO for hand detection and Transformer Encoder for sequence-to-sentence recognition.

## 🎯 Features

- **YOLO-based Hand Detection**: Supports YOLOv8/v11 and MediaPipe Hands for precise 21-keypoint hand tracking
- **Transformer Encoder**: State-of-the-art sequence modeling for sign language recognition
- **Real-time Recognition**: Live webcam streaming with continuous sign language recognition
- **CTC & Cross-Entropy Loss**: Support for both CTC and frame-level classification
- **Modular Architecture**: Fully modular, production-grade codebase
- **Training Pipeline**: Complete training infrastructure with checkpointing and metrics
- **Data Collection Tool**: Easy-to-use script for collecting labeled sign language videos
- **ONNX/TorchScript Export**: Model export for deployment

## 📁 Project Structure

```
cslr-yolo-transformer/
│── models/
│   ├── __init__.py
│   ├── transformer.py          # Transformer encoder model
│   ├── yolo.py                  # YOLO and MediaPipe wrappers
│
│── src/
│   ├── __init__.py
│   ├── dataset.py               # Dataset loader and vocabulary builder
│   ├── feature_extractor.py     # Hand keypoint feature extraction
│   ├── train.py                 # Training script
│   ├── inference.py             # Inference utilities
│   ├── utils.py                 # Utility functions
│
│── app.py                       # Real-time webcam application
│── collect_data.py              # Data collection script
│── requirements.txt             # Python dependencies
│── README.md                    # This file
│
│── dataset/                     # Dataset directory (created during data collection)
│── checkpoints/                 # Model checkpoints (created during training)
│── exports/                     # Exported models (ONNX/TorchScript)
│── logs/                        # Training logs (TensorBoard)
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- Webcam (for real-time recognition and data collection)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "from ultralytics import YOLO; print('YOLO installed')"
python -c "import mediapipe as mp; print('MediaPipe installed')"
```

## 📊 Data Collection

### Collect Sign Language Videos

Use the data collection script to capture labeled sign language videos:

```bash
python collect_data.py --label hello --output_dir ./dataset
```

**Controls:**
- `SPACE`: Start/Stop recording
- `q`: Quit
- `r`: Reset label

**Dataset Structure:**
```
dataset/
├── hello/
│   ├── hello_20231114_123456.mp4
│   ├── hello_20231114_123530.mp4
│   └── ...
├── thanks/
│   ├── thanks_20231114_123600.mp4
│   └── ...
└── ...
```

### Alternative: Pre-computed Sequences

If you have pre-computed feature sequences:

```
dataset/
├── sample1/
│   ├── seq.npy          # Feature sequence (N, feature_dim)
│   └── label.txt        # Label (e.g., "hello")
├── sample2/
│   ├── seq.npy
│   └── label.txt
└── ...
```

## 🎓 Training

### Step 1: Prepare Dataset

Ensure your dataset follows the structure above. The training script will automatically:
- Build vocabulary from dataset labels
- Split data into train/validation (80/20)
- Create data loaders with proper batching

### Step 2: Train Model

```bash
python -m src.train \
    --data_root ./dataset \
    --checkpoint_dir ./checkpoints \
    --mode video \
    --batch_size 16 \
    --epochs 100 \
    --lr 1e-4 \
    --sequence_length 30 \
    --feature_dim 126 \
    --d_model 256 \
    --nhead 8 \
    --num_layers 6 \
    --use_ctc \
    --device auto
```

### Training Arguments

- `--data_root`: Root directory of dataset (required)
- `--checkpoint_dir`: Directory to save checkpoints (default: `./checkpoints`)
- `--mode`: Dataset mode - `video` or `sequence` (default: `video`)
- `--batch_size`: Batch size (default: 16)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate (default: 1e-4)
- `--sequence_length`: Sequence length for training (default: 30)
- `--feature_dim`: Feature dimension (21*3*2=126 for two hands) (default: 126)
- `--d_model`: Transformer model dimension (default: 256)
- `--nhead`: Number of attention heads (default: 8)
- `--num_layers`: Number of encoder layers (default: 6)
- `--dim_feedforward`: Feedforward dimension (default: 1024)
- `--dropout`: Dropout probability (default: 0.1)
- `--use_ctc`: Use CTC loss (default: CrossEntropy)
- `--device`: Device - `auto`, `cpu`, `cuda` (default: `auto`)
- `--resume`: Path to checkpoint to resume from (optional)
- `--log_dir`: TensorBoard log directory (default: `./logs`)
- `--num_workers`: Data loader workers (default: 4)

### Step 3: Monitor Training

View training progress with TensorBoard:

```bash
tensorboard --logdir ./logs
```

Open `http://localhost:6006` in your browser.

### Step 4: Checkpoints

Checkpoints are saved in `--checkpoint_dir`:
- `checkpoint_epoch_N.pth`: Checkpoint after each epoch
- `best_model.pth`: Best model based on validation accuracy
- `vocabulary.json`: Vocabulary file

## 🔮 Real-Time Inference

### Run Real-Time Recognition

```bash
python app.py \
    --model_path ./checkpoints/best_model.pth \
    --vocab_path ./checkpoints/vocabulary.json \
    --camera_id 0 \
    --device auto \
    --sequence_length 30 \
    --feature_dim 126 \
    --use_ctc \
    --fps_limit 30 \
    --smoothing_window 5 \
    --confidence_threshold 0.5
```

**Controls:**
- `q`: Quit
- `r`: Reset buffer

**Arguments:**
- `--model_path`: Path to trained model checkpoint (required)
- `--vocab_path`: Path to vocabulary JSON file (optional, will try to load from checkpoint)
- `--camera_id`: Camera device ID (default: 0)
- `--device`: Device - `auto`, `cpu`, `cuda` (default: `auto`)
- `--sequence_length`: Sequence length for inference (default: 30)
- `--feature_dim`: Feature dimension (default: 126)
- `--use_ctc`: Whether model uses CTC loss (default: false)
- `--fps_limit`: Maximum FPS (default: 30, 0 for unlimited)
- `--smoothing_window`: Smoothing window size (default: 5)
- `--confidence_threshold`: Confidence threshold for predictions (default: 0.5)

## 📤 Model Export

### Export to ONNX

```python
from src.inference import SignLanguageRecognizer
from src.dataset import VocabularyBuilder

# Load vocabulary
vocabulary = VocabularyBuilder.load("./checkpoints/vocabulary.json")

# Create recognizer
recognizer = SignLanguageRecognizer(
    model_path="./checkpoints/best_model.pth",
    vocabulary=vocabulary
)

# Export to ONNX
recognizer.export_onnx("./exports/model.onnx")
```

### Export to TorchScript

```python
recognizer.export_torchscript("./exports/model.pt")
```

## 🏗️ Architecture

### YOLO + MediaPipe Hand Detection

- **YOLO**: Person detection and general object detection
- **MediaPipe Hands**: Precise 21-keypoint hand tracking
- **Hybrid Approach**: Combines YOLO for person detection with MediaPipe for hand keypoints

### Feature Extraction

- **Hand Keypoints**: 21 keypoints per hand (x, y, z coordinates)
- **Normalization**: Relative normalization (wrist-centered) or absolute (bbox-normalized)
- **Multi-hand Support**: Concatenates left and right hand features

### Transformer Encoder

- **Input**: Feature sequence (seq_len, feature_dim)
- **Positional Encoding**: Learnable sinusoidal encoding
- **Multi-head Attention**: Self-attention mechanism
- **Output**: Probability distribution over vocabulary

### Sequence Processing

- **Sequence Buffer**: Sliding window of feature frames
- **Temporal Smoothing**: Moving average or median filtering
- **Motion-based Segmentation**: Detects sign boundaries based on hand motion

## 🎨 Configuration

### Adjust Model Architecture

Edit training arguments or model initialization:

```python
model = TransformerEncoder(
    input_dim=126,           # 21 keypoints * 3 coords * 2 hands
    d_model=256,             # Model dimension
    nhead=8,                 # Attention heads
    num_layers=6,            # Encoder layers
    dim_feedforward=1024,    # Feedforward dimension
    dropout=0.1,             # Dropout
    vocab_size=100,          # Vocabulary size
    max_seq_len=512,         # Max sequence length
    use_ctc=True             # CTC or CrossEntropy
)
```

### Adjust Feature Extraction

```python
extractor = MultiHandFeatureExtractor(
    feature_dim_per_hand=63,  # 21 keypoints * 3 coords
    combine_method="concat"   # "concat", "average", or "max"
)
```

## 🐛 Troubleshooting

### CUDA Out of Memory

- Reduce `--batch_size`
- Reduce `--sequence_length`
- Use smaller model (`--d_model`, `--num_layers`)

### Low Recognition Accuracy

- Collect more training data
- Adjust `--sequence_length` (longer sequences for complex signs)
- Tune `--smoothing_window` and `--confidence_threshold`
- Try different loss functions (CTC vs CrossEntropy)

### Camera Not Working

- Check camera permissions
- Try different `--camera_id` values (0, 1, 2, ...)
- Verify camera is not in use by another application

### Import Errors

- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Verify Python version (3.8+)
- Check that project root is in Python path

## 📝 Example Usage

### Complete Workflow

1. **Collect Data:**
   ```bash
   python collect_data.py --label hello
   python collect_data.py --label thanks
   python collect_data.py --label yes
   ```

2. **Train Model:**
   ```bash
   python -m src.train --data_root ./dataset --use_ctc --epochs 50
   ```

3. **Run Inference:**
   ```bash
   python app.py --model_path ./checkpoints/best_model.pth --use_ctc
   ```

## 🤝 Contributing

This is a production-ready codebase. Feel free to:
- Add new features
- Improve existing implementations
- Fix bugs
- Optimize performance

## 📄 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [MediaPipe](https://mediapipe.dev/)
- [PyTorch](https://pytorch.org/)

## 📚 References

- Transformer Architecture: "Attention Is All You Need" (Vaswani et al., 2017)
- CTC Loss: "Connectionist Temporal Classification" (Graves et al., 2006)
- YOLO: "You Only Look Once" (Redmon et al., 2016)

---

**Happy Sign Language Recognition! 🎉**

