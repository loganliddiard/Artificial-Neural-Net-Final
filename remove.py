import os
import hashlib
from PIL import Image

# === CONFIG ===
ROOT_DIR = r"data"  # <-- change this
SPLITS_TO_PROTECT = ["train", "val"]   # test images that match any of these will be removed
TEST_SPLIT = "test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Safety: dry-run first. Set to False to actually delete.
DRY_RUN = True


def is_image(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in IMAGE_EXTS


def image_hash(path: str) -> str:
    """
    Load image, normalize to RGB, hash the raw pixel bytes.
    This ignores filenames and most metadata.
    """
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            data = img.tobytes()
        return hashlib.sha256(data).hexdigest()
    except Exception as e:
        print(f"[WARN] Could not read image {path}: {e}")
        return None


# 1) Build a set of hashes for all images in train/ & val/
protected_hashes = set()

for split in SPLITS_TO_PROTECT:
    split_dir = os.path.join(ROOT_DIR, split)
    if not os.path.isdir(split_dir):
        print(f"[WARN] Split folder not found, skipping: {split_dir}")
        continue

    print(f"[INFO] Scanning {split_dir} for protected images...")
    for root, dirs, files in os.walk(split_dir):
        for f in files:
            if not is_image(f):
                continue
            path = os.path.join(root, f)
            h = image_hash(path)
            if h is not None:
                protected_hashes.add(h)

print(f"[INFO] Collected {len(protected_hashes)} unique protected image hashes from {SPLITS_TO_PROTECT}")

# 2) Walk through test/ and find images whose hash is in protected_hashes
test_dir = os.path.join(ROOT_DIR, TEST_SPLIT)
if not os.path.isdir(test_dir):
    raise FileNotFoundError(f"Test folder not found: {test_dir}")

to_delete = []

print(f"[INFO] Scanning {test_dir} for duplicates...")
for root, dirs, files in os.walk(test_dir):
    for f in files:
        if not is_image(f):
            continue
        path = os.path.join(root, f)
        h = image_hash(path)
        if h is None:
            continue
        if h in protected_hashes:
            to_delete.append(path)

print(f"[INFO] Found {len(to_delete)} duplicate image(s) in test/ to remove.")

# 3) Delete (or dry-run)
if DRY_RUN:
    print("\n[DRY RUN] The following files WOULD be deleted:")
    for p in to_delete[:50]:  # only show first 50 for sanity
        print("  ", p)
    if len(to_delete) > 50:
        print(f"  ... and {len(to_delete) - 50} more.")
else:
    for p in to_delete:
        try:
            os.remove(p)
            print("[DELETED]", p)
        except Exception as e:
            print("[ERROR] Could not delete", p, "->", e)

    print(f"\n[INFO] Finished. Deleted {len(to_delete)} file(s) from test/.")
