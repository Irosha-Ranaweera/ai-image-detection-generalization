import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms

from src.data.transforms import FFTHighPass


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(data_dir: Path, split: str, class_name: str):
    class_dir = data_dir / split / class_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Could not find class folder: {class_dir}")

    return [
        path for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def shift_image(image: Image.Image, x_shift: int = 0, y_shift: int = 0) -> Image.Image:
    array = np.asarray(image)
    shifted = np.roll(array, shift=x_shift, axis=1)
    shifted = np.roll(shifted, shift=y_shift, axis=0)

    if x_shift > 0:
        shifted[:, :x_shift] = 255
    elif x_shift < 0:
        shifted[:, x_shift:] = 255

    if y_shift > 0:
        shifted[:y_shift, :] = 255
    elif y_shift < 0:
        shifted[y_shift:, :] = 255

    return Image.fromarray(shifted)


def main():
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "outputs/preprocessing_examples"))
    split = os.environ.get("SPLIT", "train")
    class_name = os.environ.get("CLASS_NAME", "fake")
    image_path = os.environ.get("IMAGE_PATH")
    seed = int(os.environ.get("SEED", 42))

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    if image_path:
        selected_path = Path(image_path)
    else:
        images = find_images(data_dir, split=split, class_name=class_name)
        if not images:
            raise FileNotFoundError(f"No images found in {data_dir / split / class_name}")
        selected_path = rng.choice(images)

    original = Image.open(selected_path).convert("RGB")
    resized = original.resize((224, 224))

    examples = [
        ("Original image", original),
        ("Resized to 224x224", resized),
        ("Rotated by 10 degrees", resized.rotate(10, resample=Image.BILINEAR)),
        ("Width shift", shift_image(resized, x_shift=28)),
        ("Height shift", shift_image(resized, y_shift=28)),
        ("Horizontal flip", resized.transpose(Image.FLIP_LEFT_RIGHT)),
        ("Color jitter example", transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1,
            saturation=0.1,
            hue=0.02,
        )(resized)),
        ("FFT high-pass", FFTHighPass()(resized)),
    ]

    columns = 2
    rows = (len(examples) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(9, rows * 4.2))
    axes = np.atleast_2d(axes)

    for axis in axes.flat:
        axis.axis("off")

    for index, (title, image) in enumerate(examples):
        axis = axes[index // columns][index % columns]
        axis.imshow(image)
        axis.set_title(title, fontsize=12, pad=10)
        axis.axis("off")

    fig.suptitle(
        f"Preprocessing and Augmentation Examples ({split}/{class_name})",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()

    output_path = output_dir / f"{split}_{class_name}_preprocessing_examples.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Selected image:", selected_path)
    print("Saved preprocessing example grid to:", output_path)


if __name__ == "__main__":
    main()
