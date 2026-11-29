"""Train MobileNetV2 on a pooled, patient-separated chest X-ray split.

Pools the Kaggle train/val/test folders, removes duplicate processed images,
and creates new patient-separated train/validation/test splits.

Run from the folder containing this file:
    python train_pooled.py --dataset ".\dataset\chest_xray"

These results are NOT results on Kaggle's original test split.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SIZE = 224
SEED = 42
EXTS = {".jpg", ".jpeg", ".png"}


def find_dataset(path):
    path = Path(path)
    for candidate in (path, path / "chest_xray"):
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    raise FileNotFoundError(f"No train/ and test/ folders found in {path}")


def patient_id(path, label):
    name = path.stem

    if label == 1:  # PNEUMONIA
        match = re.match(r"(person\d+)", name, re.IGNORECASE)
    else:  # NORMAL
        match = re.search(r"(IM-\d+)", name, re.IGNORECASE)

    return match.group(1).lower() if match else name.lower()


def collect(dataset):
    paths, labels, groups = [], [], []

    for split in ("train", "val", "test"):
        for label, class_name in enumerate(("NORMAL", "PNEUMONIA")):
            folder = dataset / split / class_name
            if not folder.is_dir():
                continue

            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in EXTS:
                    continue

                paths.append(path)
                labels.append(label)
                groups.append(
                    f"{class_name}:{patient_id(path, label)}"
                )

    return paths, np.array(labels), np.array(groups)


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")

    image = cv2.resize(
        image, (SIZE, SIZE), interpolation=cv2.INTER_AREA
    )
    return cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(image)


def drop_duplicates(images, paths, labels, groups):
    """Keep one copy of each identical processed image."""
    seen = {}
    keep = []

    for index, image in enumerate(images):
        digest = hashlib.sha256(image.tobytes()).digest()

        if digest in seen:
            first_index = seen[digest]
            if labels[index] != labels[first_index]:
                raise ValueError(
                    "Identical images have different labels: "
                    f"{paths[first_index]} and {paths[index]}"
                )

            print(
                f"Skipping duplicate: {paths[index].name} "
                f"== {paths[first_index].name}"
            )
            continue

        seen[digest] = index
        keep.append(index)

    keep = np.array(keep, dtype=int)
    print(
        f"Removed {len(images) - len(keep)} duplicate image(s); "
        f"{len(keep)} remain"
    )

    return (
        images[keep],
        [paths[index] for index in keep],
        labels[keep],
        groups[keep],
    )


def split_by_patient(groups, labels):
    indices = np.arange(len(groups))

    outer = GroupShuffleSplit(
        n_splits=1, test_size=0.15, random_state=SEED
    )
    trainval, test = next(
        outer.split(indices, labels, groups)
    )

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15 / 0.85,
        random_state=SEED,
    )
    train_positions, val_positions = next(
        inner.split(
            trainval,
            labels[trainval],
            groups[trainval],
        )
    )

    train = trainval[train_positions]
    validation = trainval[val_positions]
    return train, validation, test


def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.15),
    ])

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(SIZE, SIZE, 3),
    )
    base.trainable = False

    inputs = tf.keras.Input((SIZE, SIZE, 1))
    x = tf.keras.layers.Concatenate()(
        [inputs, inputs, inputs]
    )
    x = augmentation(x)
    x = tf.keras.layers.Rescaling(
        1 / 127.5, offset=-1
    )(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid"
    )(x)

    return tf.keras.Model(inputs, outputs), base


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def make_dataset(images, labels, training):
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            images[..., None].astype("float32"),
            labels.astype("float32"),
        )
    )

    if training:
        dataset = dataset.shuffle(2048, seed=SEED)

    return dataset.batch(32).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="dataset/chest_xray"
    )
    parser.add_argument(
        "--head-epochs", type=int, default=8
    )
    parser.add_argument(
        "--finetune-epochs", type=int, default=20
    )
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)

    dataset_folder = find_dataset(args.dataset)
    paths, labels, groups = collect(dataset_folder)
    print(
        f"Found {len(paths)} images before duplicate removal"
    )

    print("Loading and enhancing images...")
    images = np.stack([load(path) for path in paths])

    # Remove duplicates BEFORE splitting.
    images, paths, labels, groups = drop_duplicates(
        images, paths, labels, groups
    )

    train, validation, test = split_by_patient(
        groups, labels
    )

    for name, indices in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        print(
            f"{name}: {len(indices)} images, "
            f"{labels[indices].mean():.1%} pneumonia"
        )

    assert not (
        set(groups[train]) & set(groups[validation])
    )
    assert not (
        set(groups[train]) & set(groups[test])
    )
    assert not (
        set(groups[validation]) & set(groups[test])
    )

    weights = compute_class_weight(
        "balanced",
        classes=np.array([0, 1]),
        y=labels[train],
    )
    class_weights = {
        0: float(weights[0]),
        1: float(weights[1]),
    }

    train_ds = make_dataset(
        images[train], labels[train], True
    )
    validation_ds = make_dataset(
        images[validation], labels[validation], False
    )
    test_ds = make_dataset(
        images[test], labels[test], False
    )

    model, base = build_model()

    def early_stop(patience):
        return tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=patience,
            restore_best_weights=True,
        )

    print("Stage 1: training classifier head")
    compile_model(model, 1e-3)
    model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.head_epochs,
        class_weight=class_weights,
        callbacks=[early_stop(3)],
    )

    print("Stage 2: fine-tuning MobileNetV2")
    base.trainable = True

    for layer in base.layers[:-60]:
        layer.trainable = False

    for layer in base.layers:
        if isinstance(
            layer, tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    compile_model(model, 1e-5)
    model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.finetune_epochs,
        class_weight=class_weights,
        callbacks=[
            early_stop(5),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_auc",
                mode="max",
                factor=0.3,
                patience=2,
            ),
        ],
    )

    # Select threshold using validation data only.
    validation_probabilities = model.predict(
        validation_ds, verbose=0
    ).ravel()
    false_positive_rate, true_positive_rate, thresholds = (
        roc_curve(
            labels[validation],
            validation_probabilities,
        )
    )
    threshold = float(
        thresholds[
            np.argmax(
                true_positive_rate - false_positive_rate
            )
        ]
    )

    test_probabilities = model.predict(
        test_ds, verbose=0
    ).ravel()
    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    metrics = {
        "split": (
            "Pooled Kaggle train+val+test; duplicate images "
            "removed before patient-separated splitting. "
            "NOT the original Kaggle test split."
        ),
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "threshold_selected_on_validation": threshold,
        "test_accuracy": float(
            accuracy_score(labels[test], predictions)
        ),
        "test_balanced_accuracy": float(
            balanced_accuracy_score(
                labels[test], predictions
            )
        ),
        "test_roc_auc": float(
            roc_auc_score(
                labels[test], test_probabilities
            )
        ),
        "test_confusion_matrix": confusion_matrix(
            labels[test], predictions
        ).tolist(),
        "test_classification_report": (
            classification_report(
                labels[test],
                predictions,
                target_names=["NORMAL", "PNEUMONIA"],
                output_dict=True,
            )
        ),
    }

    RESULTS.mkdir(exist_ok=True)
    model.save(RESULTS / "mobilenetv2_pooled.keras")
    (
        RESULTS / "mobilenetv2_pooled_metrics.json"
    ).write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "test_accuracy": metrics["test_accuracy"],
                "test_balanced_accuracy": metrics[
                    "test_balanced_accuracy"
                ],
                "test_roc_auc": metrics["test_roc_auc"],
                "test_confusion_matrix": metrics[
                    "test_confusion_matrix"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()