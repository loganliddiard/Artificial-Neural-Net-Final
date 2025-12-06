import os
import math  # NEW (entropy)
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import torchvision.models as models

# -----------------------
# Config / constants
# -----------------------

# Default: road-condition classes.
# You can reassign CLASS_NAMES later (e.g. to CIFAR-10 classes)
CLASS_NAMES = ["clear", "wet", "slush", "snow"]


# -----------------------
# Dataset
# -----------------------

class RoadConditionDataset(Dataset):
    def __init__(
        self,
        labels_csv: str,
        image_root: str,
        transform=None,
        use_soft_labels: bool = True,
        drop_missing_flag: bool = True,
        add_image_prefix: bool = True,
    ):
        df = pd.read_csv(labels_csv)

        # Drop annoying index column, if present
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        # Optionally drop rows marked as missing
        if drop_missing_flag and "missing" in df.columns:
            df = df[~df["missing"]]

        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.transform = transform
        self.use_soft_labels = use_soft_labels
        self.add_image_prefix = add_image_prefix

        # Probability columns in CSV, derived from CLASS_NAMES
        # e.g. ["p_clear", "p_wet", "p_slush", "p_snow"]
        # or ["p_airplane", ..., "p_truck"] for CIFAR-10H
        self.prob_cols = [f"p_{name}" for name in CLASS_NAMES]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        filename = row["filename"]      # e.g. "2.jpg" or "image_2.jpg" or "0.png"
        if self.add_image_prefix:
            # For master.csv, disk files are "image_2.jpg"
            filename = f"image_{filename}"

        img_path = os.path.join(self.image_root, filename)

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        probs = torch.tensor(
            row[self.prob_cols].to_numpy(dtype=float),
            dtype=torch.float32
        )

        if self.use_soft_labels:
            target = probs                  # soft label (C,)
        else:
            target = torch.argmax(probs).long()  # hard class index

        return image, target


# -----------------------
# Model + loss
# -----------------------

def create_model(num_classes: int = 4) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# NEW (entropy): optional entropy-based weighting
def compute_entropy_weights(
    targets_soft: torch.Tensor,
    mode: str = "downweight_ambiguous",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    targets_soft: (B, C) soft labels
    mode:
      - "downweight_ambiguous": weight = 1 - H_norm  (low entropy -> high weight)
      - "upweight_ambiguous":   weight = H_norm      (high entropy -> high weight)
    Returns: (B,) tensor of sample weights in [0, 1].
    """
    # Clamp to avoid log(0)
    p = targets_soft.clamp(min=eps)

    B, C = p.shape
    # Normalize to sum to 1 along classes (just in case CSV isn't perfectly normalized)
    sum_p = p.sum(dim=1, keepdim=True)
    # If any rows sum to 0, replace with uniform
    zero_mask = sum_p <= 0
    if zero_mask.any():
        p[zero_mask.expand_as(p)] = 1.0 / C
        sum_p = p.sum(dim=1, keepdim=True)

    p = p / sum_p

    # Shannon entropy
    H = -(p * torch.log(p)).sum(dim=1)  # (B,)

    # Normalize by log(C) so H_norm in [0,1]
    H_norm = H / math.log(C)

    if mode == "downweight_ambiguous":
        weights = 1.0 - H_norm
    elif mode == "upweight_ambiguous":
        weights = H_norm
    else:
        # Fallback: no weighting
        weights = torch.ones_like(H_norm)

    return weights


def soft_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,  # NEW (entropy)
) -> torch.Tensor:
    """
    logits: (B, C)
    targets: (B, C) soft labels (sum ~ 1)
    sample_weights: (B,) optional per-sample weights, e.g. entropy-based.
    """
    log_probs = F.log_softmax(logits, dim=1)
    per_sample = -(targets * log_probs).sum(dim=1)  # (B,)

    if sample_weights is not None:
        per_sample = per_sample * sample_weights

    loss = per_sample.mean()
    return loss


# -----------------------
# Transforms
# -----------------------

def get_transform(train: bool):
    base = [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ]
    if train:
        aug = [
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
        return T.Compose(aug + base)
    else:
        return T.Compose(base)


# -----------------------
# Training (soft-label)
# -----------------------

def train_soft_label_cnn(
    labels_csv: str = "master.csv",
    image_root: str = "udot-labeling-images/images",
    num_epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-4,
    val_split: float = 0.2,
    device: str | None = None,
    use_soft_labels: bool = True,
    drop_missing_flag: bool = True,
    add_image_prefix: bool = True,
    entropy_weight_mode: str | None = None,  # NEW (entropy)
):
    """
    Generic soft-label trainer. Works for:
      - Road dataset (4 classes)
      - CIFAR-10H (10 classes), etc.

    Control behavior with use_soft_labels, drop_missing_flag, add_image_prefix.

    entropy_weight_mode:
      - None: no entropy weighting (standard training)
      - "downweight_ambiguous": weight = 1 - H_norm
      - "upweight_ambiguous":   weight = H_norm
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    transform = get_transform(train=True)

    dataset = RoadConditionDataset(
        labels_csv=labels_csv,
        image_root=image_root,
        transform=transform,
        use_soft_labels=use_soft_labels,
        drop_missing_flag=drop_missing_flag,
        add_image_prefix=add_image_prefix,
    )

    print(f"Total labeled rows in dataset: {len(dataset)}")

    # Train/val split
    n_total = len(dataset)
    n_val = int(val_split * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    # On Windows, num_workers=0 avoids multiprocessing issues
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=0)

    model = create_model(num_classes=len(CLASS_NAMES)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        # ---- TRAIN ----
        model.train()
        total_loss = 0.0

        for images, targets_soft in train_loader:
            images = images.to(device)
            targets_soft = targets_soft.to(device)

            # NEW (entropy): compute per-sample weights if enabled
            if entropy_weight_mode is not None:
                sample_weights = compute_entropy_weights(
                    targets_soft, mode=entropy_weight_mode
                )
            else:
                sample_weights = None

            optimizer.zero_grad()
            logits = model(images)
            loss = soft_cross_entropy(logits, targets_soft, sample_weights)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)

        avg_train_loss = total_loss / n_train

        # ---- VALIDATION ----
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0

        with torch.no_grad():
            for images, targets_soft in val_loader:
                images = images.to(device)
                targets_soft = targets_soft.to(device)
                logits = model(images)

                # NOTE: validation loss is unweighted to keep it comparable
                loss = soft_cross_entropy(logits, targets_soft)
                val_loss += loss.item() * images.size(0)

                preds = logits.softmax(dim=1).argmax(dim=1)
                hard_targets = targets_soft.argmax(dim=1)
                correct += (preds == hard_targets).sum().item()
                total += images.size(0)

        avg_val_loss = val_loss / n_val
        val_acc = correct / total if total > 0 else 0.0

        print(
            f"Epoch {epoch:02d}: "
            f"train_loss={avg_train_loss:.4f}, "
            f"val_loss={avg_val_loss:.4f}, "
            f"val_acc={val_acc:.4f}"
        )

    return model


# -----------------------
# Test-set evaluation
# -----------------------

def evaluate_on_test(
    model: nn.Module,
    device: str,
    labels_csv: str = "test_master.csv",
    image_root: str = "data/valid",   # change if needed
    batch_size: int = 16,
    use_soft_labels: bool = True,
    drop_missing_flag: bool = False,
    add_image_prefix: bool = False,
):
    model.eval()

    transform = get_transform(train=False)

    test_dataset = RoadConditionDataset(
        labels_csv=labels_csv,
        image_root=image_root,
        transform=transform,
        use_soft_labels=use_soft_labels,
        drop_missing_flag=drop_missing_flag,
        add_image_prefix=add_image_prefix,
    )

    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=0)

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, targets_soft in test_loader:
            images = images.to(device)
            targets_soft = targets_soft.to(device)

            logits = model(images)
            # test loss also unweighted
            loss = soft_cross_entropy(logits, targets_soft)
            total_loss += loss.item() * images.size(0)

            preds = logits.softmax(dim=1).argmax(dim=1)
            hard_targets = targets_soft.argmax(dim=1)
            correct += (preds == hard_targets).sum().item()
            total += images.size(0)

    avg_loss = total_loss / total
    acc = correct / total if total > 0 else 0.0

    print("\n=== Test set ===")
    print(f"test_loss={avg_loss:.4f}, test_acc={acc:.4f}")

    return avg_loss, acc


# -----------------------
# Main
# -----------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------------------------------------------
    # 1) CIFAR-10H: soft-label vs majority (10 runs each)
    # ---------------------------------------------------

    # CIFAR-10 class names
    CLASS_NAMES = [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]

    # ---------- SOFT-LABEL CIFAR-10H (10 runs) ----------
    #print("\nNow running SOFT-LABEL model on CIFAR-10H (10 runs)...")

    #cifar_soft_results = []
    NUM_RUNS = 10

    #for run in range(NUM_RUNS):
    #    print(f"\n[SOFT] Run {run+1}/{NUM_RUNS}")

    #    cifar_soft_model = train_soft_label_cnn(
    #        labels_csv="csv_files/cifar10h_soft_trainval.csv",
    #        image_root="cifar_images",
    #        num_epochs=30,
    #        batch_size=128,
    #        lr=1e-3,
            # ~10% of train+val -> ~10% overall val, since 1k held-out test
        #     val_split=0.222,
        #     device=device,
        #     use_soft_labels=True,
        #     drop_missing_flag=False,   # no 'missing' column in CIFAR-10H CSV
        #     add_image_prefix=False,    # filenames are like '0.png', '1.png', ...
        #     entropy_weight_mode=None,  # NEW: use entropy weighting here if you want
        # )

    #     avg_loss, acc = evaluate_on_test(
    #         cifar_soft_model,
    #         device=device,
    #         labels_csv="csv_files/cifar10h_soft_test.csv",
    #         image_root="cifar_images",
    #         batch_size=128,
    #         use_soft_labels=True,
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #     )

    #     cifar_soft_results.append({
    #         "run": run + 1,
    #         "test_loss": avg_loss,
    #         "test_acc": acc,
    #         "label_type": "soft",
    #         "dataset": "cifar10h",
    #     })

    # # Save soft-label CIFAR results to CSV
    # cifar_soft_df = pd.DataFrame(cifar_soft_results)
    # cifar_soft_df.to_csv("csv_files/cifar10h_soft_runs.csv", index=False)
    # print("\nSaved soft-label CIFAR-10H run results to csv_files/cifar10h_soft_runs.csv")

    # ---------- MAJORITY-VOTE CIFAR-10H (10 runs) ----------
    # print("\nNow running MAJORITY-VOTE model on CIFAR-10H (10 runs)...")

    # cifar_maj_results = []

    # for run in range(NUM_RUNS):
    #     print(f"\n[MAJORITY] Run {run+1}/{NUM_RUNS}")

    #     cifar_maj_model = train_soft_label_cnn(
    #         labels_csv="csv_files/cifar10h_majority_labels.csv",
    #         image_root="cifar_images",
    #         num_epochs=15,
    #         batch_size=128,
    #         lr=1e-3,
    #         val_split=0.222,
    #         device=device,
    #         use_soft_labels=True,      # one-hot targets, same soft CE
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #         entropy_weight_mode=None,  # can also enable/disable here
    #     )

    #     avg_loss, acc = evaluate_on_test(
    #         cifar_maj_model,
    #         device=device,
    #         labels_csv="csv_files/cifar10h_soft_test.csv",  # still evaluate vs human soft labels
    #         image_root="cifar_images",
    #         batch_size=128,
    #         use_soft_labels=True,
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #     )

    #     cifar_maj_results.append({
    #         "run": run + 1,
    #         "test_loss": avg_loss,
    #         "test_acc": acc,
    #         "label_type": "majority",
    #         "dataset": "cifar10h",
    #     })

    # # Save majority CIFAR results to CSV
    # cifar_maj_df = pd.DataFrame(cifar_maj_results)
    # cifar_maj_df.to_csv("csv_files/cifar10h_majority_runs.csv", index=False)
    # print("\nSaved majority-vote CIFAR-10H run results to csv_files/cifar10h_majority_runs.csv")

    # ---------- SOFT-ENTROPY CIFAR-10H (10 runs) ----------
    # print("\nNow running SOFT-LABELS-ENTROPY model on CIFAR-10H (10 runs)...")

    # cifar_soft_ent_results = []

    # for run in range(NUM_RUNS):
    #     print(f"\n[SOFT-ENTROPY] Run {run+1}/{NUM_RUNS}")

    #     cifar_maj_model = train_soft_label_cnn(
    #         labels_csv="csv_files/cifar10h_soft_trainval.csv",
    #         image_root="cifar_images",
    #         num_epochs=30,
    #         batch_size=128,
    #         lr=1e-3,
    #         val_split=0.222,
    #         device=device,
    #         use_soft_labels=True,      # one-hot targets, same soft CE
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #         entropy_weight_mode="downweight_ambiguous",  # can also enable/disable here
    #     )

    #     avg_loss, acc = evaluate_on_test(
    #         cifar_maj_model,
    #         device=device,
    #         labels_csv="csv_files/cifar10h_soft_test.csv",  # still evaluate vs human soft labels
    #         image_root="cifar_images",
    #         batch_size=128,
    #         use_soft_labels=True,
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #     )

    #     cifar_soft_ent_results.append({
    #         "run": run + 1,
    #         "test_loss": avg_loss,
    #         "test_acc": acc,
    #         "label_type": "majority",
    #         "dataset": "cifar10h",
    #     })

    # # Save majority CIFAR results to CSV
    # cifar_maj_df = pd.DataFrame(cifar_soft_ent_results)
    # cifar_maj_df.to_csv("csv_files/cifar10h_soft_entropy_runs.csv", index=False)
    # print("\nSaved soft-entropy CIFAR-10H run results to csv_files/cifar10h_soft_entropy_runs.csv")

    # ---------------------------------------------------
    # 2) ROAD DATASET: soft-label vs majority (single run each)
    # ---------------------------------------------------
    # print("Now running SOFT-LABEL model on ROAD dataset...")
    CLASS_NAMES = ["clear", "wet", "slush", "snow"]  # ensure correct for road




    # udot_soft_results = []

    # for run in range(NUM_RUNS):
    # # train and test soft labels
    #     road_soft_model = train_soft_label_cnn(
    #         labels_csv="csv_files/soft_master.csv",
    #         image_root="udot-labeling-images/images",
    #         num_epochs=15,
    #         batch_size=16,
    #         lr=1e-4,
    #         device=device,
    #         use_soft_labels=True,
    #         drop_missing_flag=True,
    #         add_image_prefix=True,
    #         entropy_weight_mode=None,  # optional: use here too
    #     )

    #     # AFTER training, evaluate on your YOLO-based test set
    #     avg_loss, acc = evaluate_on_test(
    #         road_soft_model,
    #         device=device,
    #         labels_csv="csv_files/test_master.csv",
    #         image_root="test_images",
    #         batch_size=16,
    #         use_soft_labels=True,
    #         drop_missing_flag=False,
    #         add_image_prefix=False,
    #     )
    #     udot_soft_results.append({
    #         "run": run + 1,
    #         "test_loss": avg_loss,
    #         "test_acc": acc,
    #         "label_type": "soft",
    #         "dataset": "udot",
    #     })


    #     # Save majority CIFAR results to CSV
    # cifar_maj_df = pd.DataFrame(udot_soft_results)
    # cifar_maj_df.to_csv("csv_files/udot_soft_results_runs.csv", index=False)
    # print("\nSaved soft-entropy CIFAR-10H run results to csv_files/udot_soft_results_runs.csv")


    print("Now running majority-vote model on ROAD dataset...")


    udot_maj_results = []

    for run in range(NUM_RUNS):
    # Here majority_master.csv is already one-hot, but we still treat it as "soft"
        road_maj_model = train_soft_label_cnn(
            labels_csv="csv_files/majority_master.csv",
            image_root="udot-labeling-images/images",
            num_epochs=10,
            batch_size=16,
            lr=1e-4,
            device=device,
            use_soft_labels=True,      # still soft CE, but targets are one-hot
            drop_missing_flag=True,
            add_image_prefix=True,
            entropy_weight_mode=None,  # optional
        )

        avg_loss, acc = evaluate_on_test(
            road_maj_model,
            device=device,
            labels_csv="csv_files/test_master.csv",
            image_root="test_images",
            batch_size=16,
            use_soft_labels=True,
            drop_missing_flag=False,
            add_image_prefix=False,
        )


        udot_maj_results.append({
            "run": run + 1,
            "test_loss": avg_loss,
            "test_acc": acc,
            "label_type": "soft",
            "dataset": "udot",
        })


        # Save majority CIFAR results to CSV
    cifar_maj_df = pd.DataFrame(udot_maj_results)
    cifar_maj_df.to_csv("csv_files/udot_maj_results_runs.csv", index=False)
    print("\nSaved soft-entropy CIFAR-10H run results to csv_files/udot_maj_results_runs.csv")




    print("\nNow running SOFT-LABELS-ENTROPY model on CIFAR-10H (10 runs)...")

    udot_soft_ent_results = []

    for run in range(NUM_RUNS):
    # train and test soft labels
        road_soft_model = train_soft_label_cnn(
            labels_csv="csv_files/soft_master.csv",
            image_root="udot-labeling-images/images",
            num_epochs=15,
            batch_size=16,
            lr=1e-4,
            device=device,
            use_soft_labels=True,
            drop_missing_flag=True,
            add_image_prefix=True,
            entropy_weight_mode="downweight_ambiguous",  # optional: use here too
        )

        # AFTER training, evaluate on your YOLO-based test set
        avg_loss, acc = evaluate_on_test(
            road_soft_model,
            device=device,
            labels_csv="csv_files/test_master.csv",
            image_root="test_images",
            batch_size=16,
            use_soft_labels=True,
            drop_missing_flag=False,
            add_image_prefix=False,
        )
        udot_soft_ent_results.append({
            "run": run + 1,
            "test_loss": avg_loss,
            "test_acc": acc,
            "label_type": "soft",
            "dataset": "udot",
        })


        # Save majority CIFAR results to CSV
    cifar_maj_df = pd.DataFrame(udot_soft_ent_results)
    cifar_maj_df.to_csv("csv_files/udot_soft_ent_results_runs.csv", index=False)
    print("\nSaved soft-entropy CIFAR-10H run results to csv_files/udot_soft_ent_results_runs.csv")

