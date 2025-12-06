import pandas as pd

#df = pd.read_csv("soft_labels2.csv")

import os
import re

import os
import re

# 🔧 Update this to your data root
DATA_DIR = r"data"

# Match things like: image_461_jpg.rf.abc123.jpg
# Captures the 461 part
ID_PATTERN = re.compile(r"_(\d+)_jpg\.rf", re.IGNORECASE)

found_ids = set()
paths_by_id = {}

for root, dirs, files in os.walk(DATA_DIR):
    for fname in files:
        match = ID_PATTERN.search(fname)
        if not match:
            continue

        img_id = int(match.group(1))

        # Only care about IDs 1–500
        if 1 <= img_id <= 500:
            found_ids.add(img_id)
            full_path = os.path.join(root, fname)
            paths_by_id.setdefault(img_id, []).append(full_path)

# All target IDs
all_ids = set(range(1, 501))
missing_ids = sorted(all_ids - found_ids)

print(f"✅ Found {len(found_ids)} IDs (1–500)")
print(f"❌ Missing {len(missing_ids)} IDs")

print("\nMissing IDs:", missing_ids)

df = pd.read_csv("soft_label2.csv")

df["missing"] = df["image_id"].isin(missing_ids)

df = df[df["missing"] == False]

df_dropped = df.drop('missing', axis=1)

df_dropped.to_csv("master.csv")







