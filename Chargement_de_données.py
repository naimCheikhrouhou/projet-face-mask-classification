"""
Module de donnees reutilisable - Face Mask Classification

Utilisation dans les fichiers de modeles :
    from data_loader import get_datasets, IMG_SIZE
    train_ds, val_ds, test_ds, class_names = get_datasets()

Execution directe (python data_loader.py) : lance les verifications
(distribution des classes, exemples d'augmentation, benchmark).
"""
import os
import glob
import time
import random
import zipfile
import subprocess
import sys
from collections import Counter

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

# ----------------------------- Configuration -----------------------------
SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
VAL_SPLIT = 0.2
AUTOTUNE = tf.data.AUTOTUNE
DATA_ROOT = "FaceMaskDataset"
FILE_ID = "1h4ek1Gh5qYY7UfEWcnVK0uZ-oaaxUPj"
TRAIN_DIR = None   # mettre un chemin ici si la detection automatique echoue
TEST_DIR = None


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------- Donnees brutes -----------------------------
def download_data():
    if os.path.exists(DATA_ROOT):
        return
    try:
        import gdown
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown
    gdown.download(id=FILE_ID, output="facemask_data", quiet=False)
    if not zipfile.is_zipfile("facemask_data"):
        raise RuntimeError("Fichier non zip : telecharge et extrais-le a la main dans ./facemask")
    with zipfile.ZipFile("facemask_data") as z:
        z.extractall(DATA_ROOT)


def find_dir(name):
    for p in glob.glob(os.path.join(DATA_ROOT, "**", "*"), recursive=True):
        if os.path.isdir(p) and os.path.basename(p).lower() == name:
            return p
    raise FileNotFoundError(f"Dossier '{name}' introuvable : renseigne TRAIN_DIR / TEST_DIR.")


def remove_corrupted(root):
    bad, total = 0, 0
    for path in glob.glob(os.path.join(root, "**", "*.*"), recursive=True):
        if not path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        total += 1
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception:
            os.remove(path)
            bad += 1
    print(f"{root} : {total} images verifiees, {bad} corrompues supprimees")


# ----------------------------- Pipeline -----------------------------
def build_augmentation():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


_augmentation = None


def _augment(x, y):
    global _augmentation
    if _augmentation is None:
        _augmentation = build_augmentation()
    x = _augmentation(tf.cast(x, tf.float32), training=True)
    return tf.clip_by_value(x, 0.0, 255.0), y


def _to_uint8(x, y):
    return tf.cast(x, tf.uint8), y


def _normalize(x, y):
    return tf.cast(x, tf.float32) / 255.0, y


def prepare(ds, training=False, batch_size=BATCH_SIZE, augment=True):
    ds = ds.map(_to_uint8, num_parallel_calls=AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(2000, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if training and augment:
        ds = ds.map(_augment, num_parallel_calls=AUTOTUNE)
    ds = ds.map(_normalize, num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def get_raw_datasets(check_images=False):
    """Retourne (raw_train, raw_val, raw_test) non groupes, avant pipeline."""
    set_seed()
    download_data()
    train_dir = TRAIN_DIR or find_dir("train224")
    test_dir = TEST_DIR or find_dir("test224")
    if check_images:
        remove_corrupted(train_dir)
        remove_corrupted(test_dir)

    args = dict(image_size=IMG_SIZE, batch_size=None, label_mode="binary", seed=SEED)
    raw_train = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=VAL_SPLIT, subset="training", **args)
    raw_val = keras.utils.image_dataset_from_directory(
        train_dir, validation_split=VAL_SPLIT, subset="validation", **args)
    raw_test = keras.utils.image_dataset_from_directory(test_dir, shuffle=False, **args)
    return raw_train, raw_val, raw_test


def get_datasets(batch_size=BATCH_SIZE, augment=True, check_images=False):
    """
    Point d'entree pour les fichiers de modeles.
    Retourne train_ds, val_ds, test_ds, class_names.
    Les images sont normalisees dans [0, 1] ; l'augmentation n'est appliquee qu'au train.
    Pour un modele pre-entraine qui attend un autre format, utiliser get_raw_datasets()
    puis prepare() avec une normalisation adaptee.
    """
    raw_train, raw_val, raw_test = get_raw_datasets(check_images)
    class_names = raw_train.class_names
    train_ds = prepare(raw_train, training=True, batch_size=batch_size, augment=augment)
    val_ds = prepare(raw_val, batch_size=batch_size)
    test_ds = prepare(raw_test, batch_size=batch_size)
    return train_ds, val_ds, test_ds, class_names


# ----------------------------- Verifications -----------------------------
def _class_counts(ds):
    return Counter(os.path.basename(os.path.dirname(p)) for p in ds.file_paths)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    raw_train, raw_val, raw_test = get_raw_datasets(check_images=True)
    class_names = raw_train.class_names
    print("Classes :", class_names)

    counts = {"train": _class_counts(raw_train), "val": _class_counts(raw_val),
              "test": _class_counts(raw_test)}
    for k, v in counts.items():
        print(f"{k:>5} : {dict(v)}  (total {sum(v.values())})")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for a, (k, v) in zip(ax, counts.items()):
        a.bar(list(v.keys()), list(v.values()), color=["#4C72B0", "#DD8452"])
        a.set_title(k)
    plt.tight_layout()
    plt.savefig("distribution_classes.png", dpi=150)

    imgs, lbls = next(iter(raw_train.batch(4)))
    plt.figure(figsize=(12, 6))
    for i in range(4):
        plt.subplot(2, 4, i + 1)
        plt.imshow(imgs[i].numpy().astype("uint8"))
        plt.axis("off")
        plt.title(class_names[int(lbls[i][0])], fontsize=9)
        aug, _ = _augment(imgs[i][None], lbls[i])
        plt.subplot(2, 4, i + 5)
        plt.imshow(aug[0].numpy().astype("uint8"))
        plt.axis("off")
        plt.title("Augmentee", fontsize=9)
    plt.tight_layout()
    plt.savefig("augmentation_exemples.png", dpi=150)
    plt.show()

    train_ds, val_ds, test_ds, _ = get_datasets()
    x, y = next(iter(train_ds))
    print("Batch :", x.shape, x.dtype, "| plage [%.2f, %.2f]" % (x.numpy().min(), x.numpy().max()))
    for e in range(2):
        t0 = time.time()
        n = sum(len(b[0]) for b in train_ds)
        dt = time.time() - t0
        print(f"Passage {e + 1} : {dt:.1f} s ({n / dt:,.0f} img/s)")