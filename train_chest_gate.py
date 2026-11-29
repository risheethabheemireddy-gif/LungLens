"""Train a separate chest-X-ray-versus-other-image screen for app.py.

Usage: python train_chest_gate.py --dataset dataset/chest_xray/chest_xray
Add other-anatomy X-rays and ordinary images to negative_images first.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
SIZE = (224, 224)
SEED = 42


def files(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "chest_xray" / "chest_xray",
                        help="Folder containing train/NORMAL and train/PNEUMONIA")
    parser.add_argument("--negatives", type=Path, default=ROOT / "negative_images",
                        help="Folder containing non-chest X-rays and other images")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    positives = files(args.dataset / "train" / "NORMAL") + files(args.dataset / "train" / "PNEUMONIA")
    negatives = files(args.negatives)
    if len(positives) < 100 or len(negatives) < 100:
        parser.error(f"At least 100 chest and 100 non-chest images required; "
                     f"found {len(positives)} and {len(negatives)}.")

    # Split the two classes independently. Never use the pneumonia test split here.
    rng = np.random.default_rng(SEED)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    p_val = max(20, round(len(positives) * 0.2))
    n_val = max(20, round(len(negatives) * 0.2))
    val_files = positives[:p_val] + negatives[:n_val]
    val_labels = np.array([1] * p_val + [0] * n_val, dtype=np.float32)
    train_files = positives[p_val:] + negatives[n_val:]
    train_labels = np.array([1] * (len(positives) - p_val) +
                            [0] * (len(negatives) - n_val), dtype=np.float32)

    def dataset(paths, labels, shuffle):
        path_strings = [str(p) for p in paths]
        ds = tf.data.Dataset.from_tensor_slices((path_strings, labels))
        if shuffle:
            ds = ds.shuffle(len(path_strings), seed=SEED)

        def decode(path, label):
            raw = tf.io.read_file(path)
            # decode_image supports JPEG, PNG, BMP and GIF; static shape is needed for batching.
            img = tf.io.decode_image(raw, channels=3, expand_animations=False)
            img.set_shape((None, None, 3))
            img = tf.image.resize(img, SIZE)
            return img, label

        return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)

    tf.keras.utils.set_random_seed(SEED)
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.RandomRotation(.02)(inputs)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)
    backbone = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                                  input_shape=(224, 224, 3))
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    model.fit(dataset(train_files, train_labels, True),
              validation_data=dataset(val_files, val_labels, False),
              epochs=args.epochs,
              class_weight={0: len(train_labels) / (2 * sum(train_labels == 0)),
                            1: len(train_labels) / (2 * sum(train_labels == 1))},
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                            restore_best_weights=True)])
    scores = model.predict(dataset(val_files, val_labels, False), verbose=0).reshape(-1)
    # Set the threshold strictly above the 95th percentile of held-out non-chest scores.
    # This targets a low false-accept rate on this validation set, not a guarantee on new images.
    threshold = min(1.0, float(np.quantile(scores[val_labels == 0], .95)) + 1e-6)
    chest_accept = float(np.mean(scores[val_labels == 1] >= threshold))
    non_chest_reject = float(np.mean(scores[val_labels == 0] < threshold))
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    model.save(output / "chest_gate.keras")
    report = {"threshold": threshold, "validation_chest_accept_rate": chest_accept,
              "validation_non_chest_reject_rate": non_chest_reject,
              "validation_chest_count": p_val, "validation_non_chest_count": n_val}
    (output / "chest_gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved results/chest_gate.keras and results/chest_gate.json")


if __name__ == "__main__":
    main()
