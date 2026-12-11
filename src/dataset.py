"""
dataset.py
----------
PyTorch Dataset wrapper and transforms for the processed burn-severity
folder structure (data/processed/<split>/<class_name>/*.jpg).

Augmentation notes:
- Rotation/flip are safe (burn appearance is orientation-independent).
- Color jitter is applied CONSERVATIVELY — burn color/tone is part of
  what defines severity (e.g. white/charred = third-degree), so we
  only allow small brightness/contrast jitter, not hue shifts.
"""

from pathlib import Path
from torchvision import datasets, transforms

IMAGE_SIZE = 224  # standard EfficientNet-B0 input size

CLASS_NAMES = ["first_degree", "second_degree", "third_degree"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.0, hue=0.0),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_dataset(split: str, data_root: str = "data/processed"):
    """
    split: 'train', 'val', or 'test'.
    Returns an ImageFolder dataset. Class-to-index mapping is
    alphabetical by folder name: first_degree=0, second_degree=1,
    third_degree=2 (matches CLASS_NAMES order).
    """
    split_dir = Path(data_root) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"{split_dir} not found. Run `python src/prepare_data.py` first."
        )

    transform = train_transforms if split == "train" else eval_transforms
    dataset = datasets.ImageFolder(root=str(split_dir), transform=transform)

    assert dataset.classes == CLASS_NAMES, (
        f"Unexpected class folders {dataset.classes}, expected {CLASS_NAMES}. "
        f"Check data/processed/{split}/ subfolder names."
    )
    return dataset
