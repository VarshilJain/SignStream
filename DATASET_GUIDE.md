# Simple Dataset Loading Guide

## ✨ Super Easy Dataset Setup

Just put your videos in folders - that's it! The system handles everything automatically.

## 📁 Your Dataset Structure

Simply create folders named after your sign labels and put videos inside:

```
dataset/
├── green color/
│   ├── video1.mp4
│   ├── video2.mp4
│   ├── video3.mp4
│   └── ... (any number of videos)
├── yellow color/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ... (any number of videos)
└── pink color/
    ├── video1.mp4
    ├── video2.mp4
    └── ... (any number of videos)
```

**That's all you need!** The folder name becomes the label automatically.

## 🚀 Usage

### Option 1: Automatic (Recommended)

```python
from src.dataset import SignLanguageDataset

# Just provide the dataset path - everything else is automatic!
dataset = SignLanguageDataset(
    data_root="./dataset"  # That's it!
)
```

The system will:
- ✅ Automatically detect folder names as labels
- ✅ Build vocabulary automatically
- ✅ Load all videos from all folders
- ✅ Support multiple video formats (mp4, avi, mov, mkv, etc.)

### Option 2: Training Script

Just run the training script with your dataset path:

```bash
python -m src.train --data_root ./dataset
```

That's it! The training script will:
- ✅ Auto-build vocabulary from folder names
- ✅ Save vocabulary to `checkpoints/vocabulary.json`
- ✅ Load all videos automatically
- ✅ Split into train/val (80/20)
- ✅ Start training

## 📋 Supported Video Formats

The system automatically supports:
- `.mp4` (recommended)
- `.avi`
- `.mov`
- `.mkv`
- `.flv`
- `.wmv`
- `.webm`

Just put videos in the folders - no need to convert formats!

## 🔍 What Happens Automatically

1. **Folder Scanning**: System scans `./dataset` directory
2. **Label Detection**: Each folder name becomes a label
   - `green color` → label: "green color"
   - `yellow color` → label: "yellow color"
   - `pink color` → label: "pink color"
3. **Vocabulary Building**: Automatically creates vocabulary:
   ```
   {
     "<blank>": 0,
     "<unk>": 1,
     "green color": 2,
     "pink color": 3,
     "yellow color": 4
   }
   ```
4. **Video Loading**: Finds all videos in each folder
5. **Feature Extraction**: Processes videos to extract hand keypoints
6. **Caching**: Saves extracted features for faster loading next time

## 📊 Dataset Information

When you load the dataset, you'll see:

```
Scanning dataset directory: ./dataset
  ✓ 'green color': 10 video(s)
  ✓ 'pink color': 8 video(s)
  ✓ 'yellow color': 12 video(s)
Loaded 30 samples from 3 classes
```

## 💡 Tips

1. **Folder Names**: Use descriptive folder names - they become your labels
2. **Video Organization**: Put all videos of the same sign in the same folder
3. **Naming**: Video filenames don't matter - just put them in the right folder
4. **Minimum Videos**: Try to have at least 5-10 videos per class for better training
5. **Consistency**: Record videos in similar lighting/background conditions

## 🎯 Example Workflow

1. **Create folders:**
   ```bash
   mkdir -p dataset/green\ color
   mkdir -p dataset/yellow\ color
   mkdir -p dataset/pink\ color
   ```

2. **Put videos in folders:**
   ```bash
   # Move your green color sign videos
   mv /path/to/videos/*.mp4 dataset/green\ color/
   
   # Move your yellow color sign videos
   mv /path/to/videos/*.mp4 dataset/yellow\ color/
   
   # Move your pink color sign videos
   mv /path/to/videos/*.mp4 dataset/pink\ color/
   ```

3. **Run training:**
   ```bash
   python -m src.train --data_root ./dataset
   ```

That's it! No manual vocabulary building, no configuration - just put videos in folders and train!

## 🐛 Troubleshooting

**Problem**: "No samples found in dataset directory"
- **Solution**: Make sure you have folders (not just files) in the dataset directory
- **Solution**: Check that folders contain video files (.mp4, .avi, etc.)

**Problem**: "Label not in vocabulary"
- **Solution**: Make sure folder names match exactly (case-sensitive)
- **Solution**: Don't use special characters in folder names if possible

**Problem**: Videos not loading
- **Solution**: Check video file format - try converting to .mp4
- **Solution**: Make sure videos are not corrupted

## 📝 Advanced Usage

If you need more control, you can still manually provide vocabulary:

```python
from src.dataset import SignLanguageDataset, VocabularyBuilder

# Manually build vocabulary
vocab = VocabularyBuilder.build_from_dataset("./dataset")
VocabularyBuilder.save(vocab, "./checkpoints/vocab.json")

# Use custom vocabulary
dataset = SignLanguageDataset(
    data_root="./dataset",
    vocabulary=vocab  # Provide manually
)
```

But for most cases, the automatic mode is all you need!

---

**That's it! Just put videos in folders and you're ready to go! 🎉**

