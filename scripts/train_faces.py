"""Train LBPH face recognizer from captured face images."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_dataset(root: Path) -> tuple[list[np.ndarray], list[int], dict[int, str]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    label_map: dict[int, str] = {}

    for idx, person_dir in enumerate(sorted(p for p in root.iterdir() if p.is_dir())):
        label_map[idx] = person_dir.name
        for img_path in person_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img)
                labels.append(idx)

    return images, labels, label_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/faces", help="Root directory with label subfolders")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"No data found at {root}. Run capture_faces.py first.")
        return

    images, labels, label_map = load_dataset(root)
    if not images:
        print("No training images found.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "face_recognizer.yml"
    recognizer.write(str(model_path))

    labels_path = models_dir / "face_recognizer.yml.labels.txt"
    with labels_path.open("w", encoding="utf-8") as f:
        for idx, name in label_map.items():
            f.write(f"{idx}:{name}\n")

    print(f"Trained on {len(images)} images, {len(label_map)} labels.")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
