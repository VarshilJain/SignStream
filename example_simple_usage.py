"""
Simple Example: How to Load Dataset with Your Folders
Just put your videos in folders and run!
"""

from src.dataset import SignLanguageDataset
from torch.utils.data import DataLoader
from src.dataset import collate_fn

# Your dataset structure:
# dataset/
#   ├── green color/
#   │   ├── video1.mp4
#   │   ├── video2.mp4
#   │   └── ...
#   ├── yellow color/
#   │   ├── video1.mp4
#   │   └── ...
#   └── pink color/
#       ├── video1.mp4
#       └── ...

# That's it! Just specify the folder path
dataset = SignLanguageDataset(
    data_root="./dataset",  # Path to your dataset folder
    vocabulary=None,         # Auto-built from folder names!
    sequence_length=30,      # Optional: default is 30
    cache_features=True      # Optional: cache for faster loading
)

print(f"\n✓ Dataset loaded successfully!")
print(f"  - Total samples: {len(dataset)}")
print(f"  - Classes: {list(dataset.vocabulary.keys())[2:]}")  # Skip <blank> and <unk>
print(f"  - Vocabulary: {dataset.vocabulary}")

# Create DataLoader (for training)
dataloader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4
)

# Use it in training loop
print("\n✓ DataLoader created! Ready for training.")
print("\nExample batch:")
for batch in dataloader:
    print(f"  - Batch size: {batch['sequences'].shape[0]}")
    print(f"  - Sequence shape: {batch['sequences'].shape}")
    print(f"  - Labels: {batch['label_strs']}")
    break  # Just show first batch

print("\n🎉 That's all! Your dataset is ready to use!")

