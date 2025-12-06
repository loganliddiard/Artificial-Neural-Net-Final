import os
import re
import pandas as pd

# 🔧 CHANGE THIS to your YOLO-style test root
# e.g. "udot-test-classification" or wherever the clear/wet/slush/snow folders live
TEST_ROOT = "data/valid"

CLASS_NAMES = ["clear", "wet", "slush", "snow"]

# Valid image extensions (extend if needed)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

rows = []

for cls in CLASS_NAMES:
    class_dir = os.path.join(TEST_ROOT, cls)
    if not os.path.isdir(class_dir):
        print(f"⚠️ Warning: class dir not found: {class_dir}")
        continue

    for root, _, files in os.walk(class_dir):
        for fname in files:
            if not fname.lower().endswith(IMG_EXTS):
                continue

            full_path = os.path.join(root, fname)

            # Try to extract a numeric ID from the filename, if present
            # e.g., "image_123.jpg" or "image_123_jpg.rf.abc.jpg" -> 123
            m = re.search(r"(\d+)", fname)
            image_id = int(m.group(1)) if m else None

            # One-hot “soft” labels
            p_clear = 1.0 if cls == "clear" else 0.0
            p_wet   = 1.0 if cls == "wet"   else 0.0
            p_slush = 1.0 if cls == "slush" else 0.0
            p_snow  = 1.0 if cls == "snow"  else 0.0

            row = {
                "image_id": image_id,
                "filename": fname,     # basename only; you’ll pass TEST_ROOT as image_root later
                "p_clear": p_clear,
                "p_wet":   p_wet,
                "p_slush": p_slush,
                "p_snow":  p_snow,
                "max_p": 1.0,
                "entropy": 0.0,
                "n_raters": 1,
            }
            rows.append(row)

print(f"Found {len(rows)} images across classes:", CLASS_NAMES)

df = pd.DataFrame(rows)

# Save out the test CSV
out_csv = "test_master.csv"
df.to_csv(out_csv, index=False)
print(f"✅ Wrote {out_csv}")
