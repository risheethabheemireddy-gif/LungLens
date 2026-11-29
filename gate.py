"""Chest X-ray gate for LungLens: rejects anything that is not a chest X-ray.

Build once (needs your Kaggle chest_xray dataset):
    python gate.py build --dataset dataset/chest_xray
Optional, makes it stricter: add --negatives path/to/other_xrays_and_photos
Test one image:
    python gate.py check some_image.jpg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXTRACTOR_PATH = RESULTS / "gate_extractor.keras"
REFERENCE_PATH = RESULTS / "gate_reference.npz"
SIZE = (224, 224)
K = 5
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def quick_checks(image):
    """Cheap rules: reject tiny images and colour photos. Returns (ok, reason)."""
    width, height = image.size
    if min(width, height) < 150:
        return False, "The image resolution is too low to be a chest X-ray."
    if not 0.5 <= width / height <= 2.0:
        return False, "The image shape does not match a chest X-ray."
    arr = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32)
    colour = np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    if colour > 10:
        return False, "This looks like a colour photo, not an X-ray."
    return True, ""


def _embed(extractor, batch):
    """Batch of RGB float32 images (0-255) -> L2-normalised MobileNetV2 features."""
    import tensorflow as tf
    x = tf.keras.applications.mobilenet_v2.preprocess_input(batch.copy())
    feats = np.asarray(extractor.predict(x, verbose=0), dtype=np.float32)
    return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)


def _resize(image):
    return np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR), dtype=np.float32)


def _knn_score(ref, feats):
    """Mean cosine similarity to the K closest reference chest X-rays."""
    sims = feats @ ref.T
    return np.sort(sims, axis=1)[:, -K:].mean(axis=1)


class ChestGate:
    def __init__(self):
        import tensorflow as tf
        if not (EXTRACTOR_PATH.is_file() and REFERENCE_PATH.is_file()):
            raise FileNotFoundError("Chest X-ray gate not built yet. Run:\n"
                                    "python gate.py build --dataset dataset/chest_xray")
        self.extractor = tf.keras.models.load_model(EXTRACTOR_PATH, compile=False)
        data = np.load(REFERENCE_PATH)
        self.ref, self.threshold = data["ref"], float(data["threshold"])

    def check(self, image):
        """Returns (accepted, reason, similarity)."""
        ok, reason = quick_checks(image)
        if not ok:
            return False, reason, 0.0
        sim = float(_knn_score(self.ref, _embed(self.extractor, _resize(image)[None]))[0])
        if sim < self.threshold:
            return False, "This does not look like a chest X-ray. Please choose a chest X-ray image.", sim
        return True, "", sim


# ---------------------------------------------------------------- building
def _images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)


def _features(extractor, paths, batch=64):
    out = []
    for i in range(0, len(paths), batch):
        arrays = []
        for p in paths[i:i + batch]:
            try:
                with Image.open(p) as im:
                    arrays.append(_resize(im))
            except Exception:
                continue
        if arrays:
            out.append(_embed(extractor, np.stack(arrays)))
        print(f"  {min(i + batch, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.concatenate(out)


def _find_dataset(path):
    path = Path(path)
    for cand in (path, path / "chest_xray"):
        if (cand / "train").is_dir() and (cand / "test").is_dir():
            return cand
    raise FileNotFoundError(f"Could not find train/ and test/ folders inside {path}")


def build(dataset, negatives=None, percentile=2.0, ref_size=2000):
    import tensorflow as tf
    dataset = _find_dataset(dataset)
    RESULTS.mkdir(exist_ok=True)
    extractor = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                                  pooling="avg", input_shape=(*SIZE, 3))
    extractor.save(EXTRACTOR_PATH)

    rng = np.random.default_rng(42)
    train = _images(dataset / "train")
    train = [train[i] for i in rng.permutation(len(train))[:ref_size]]
    print(f"Embedding {len(train)} reference chest X-rays...")
    ref = _features(extractor, train)

    calib = _images(dataset / "test")
    print(f"Calibrating on {len(calib)} held-out chest X-rays...")
    good = _knn_score(ref, _features(extractor, calib))
    threshold = float(np.percentile(good, percentile))
    print(f"Chest X-ray similarity: min {good.min():.3f}, median {np.median(good):.3f}")

    if negatives:
        neg_paths = _images(negatives)
        print(f"Checking {len(neg_paths)} negative images...")
        bad = _knn_score(ref, _features(extractor, neg_paths))
        print(f"Negatives: median {np.median(bad):.3f}, max {bad.max():.3f}")
        # strict: never go below the 99th percentile of the negatives
        threshold = max(threshold, float(np.percentile(bad, 99)) + 0.005)
        print(f"Negatives wrongly accepted: {(bad >= threshold).sum()}/{len(bad)}")
    print(f"Real chest X-rays accepted: {(good >= threshold).mean():.1%}")

    np.savez(REFERENCE_PATH, ref=ref, threshold=threshold)
    print(f"Threshold {threshold:.3f}. Saved to {REFERENCE_PATH}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dataset", required=True)
    b.add_argument("--negatives", help="folder of non-chest images (other X-rays, photos)")
    b.add_argument("--percentile", type=float, default=2.0,
                   help="lower = accept more real chest X-rays, higher = stricter")
    c = sub.add_parser("check")
    c.add_argument("image")
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.dataset, args.negatives, args.percentile)
    else:
        with Image.open(args.image) as im:
            ok, reason, sim = ChestGate().check(im.convert("RGB"))
        print("ACCEPTED" if ok else f"REJECTED: {reason}", f"(similarity {sim:.3f})")


if __name__ == "__main__":
    main()
