from model import train_soft_label_cnn, evaluate_on_test
import pandas as pd
import torch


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
    print("\nNow running SOFT-LABEL model on CIFAR-10H (10 runs)...")

    cifar_soft_results = []
    NUM_RUNS = 10

    for run in range(NUM_RUNS):
        print(f"\n[SOFT] Run {run+1}/{NUM_RUNS}")

        cifar_soft_model = train_soft_label_cnn(
            labels_csv="csv_files/cifar10h_soft_trainval.csv",
            image_root="cifar_images",
            num_epochs=30,
            batch_size=128,
            lr=1e-3,
            # ~10% of train+val -> ~10% overall val, since 1k held-out test
            val_split=0.222,
            device=device,
            use_soft_labels=True,
            drop_missing_flag=False,   # no 'missing' column in CIFAR-10H CSV
            add_image_prefix=False,    # filenames are like '0.png', '1.png', ...
        )

        avg_loss, acc = evaluate_on_test(
            cifar_soft_model,
            device=device,
            labels_csv="csv_files/cifar10h_soft_test.csv",
            image_root="cifar_images",
            batch_size=128,
            use_soft_labels=True,
            drop_missing_flag=False,
            add_image_prefix=False,
        )

        cifar_soft_results.append({
            "run": run + 1,
            "test_loss": avg_loss,
            "test_acc": acc,
            "label_type": "soft",
            "dataset": "cifar10h",
        })

    # Save soft-label CIFAR results to CSV
    cifar_soft_df = pd.DataFrame(cifar_soft_results)
    cifar_soft_df.to_csv("csv_files/cifar10h_soft_runs.csv", index=False)
    print("\nSaved soft-label CIFAR-10H run results to csv_files/cifar10h_soft_runs.csv")

    # ---------- MAJORITY-VOTE CIFAR-10H (10 runs) ----------
    print("\nNow running MAJORITY-VOTE model on CIFAR-10H (10 runs)...")

    cifar_maj_results = []

    for run in range(NUM_RUNS):
        print(f"\n[MAJORITY] Run {run+1}/{NUM_RUNS}")

        cifar_maj_model = train_soft_label_cnn(
            labels_csv="csv_files/cifar10h_majority_trainval.csv",
            image_root="cifar_images",
            num_epochs=15,
            batch_size=128,
            lr=1e-3,
            val_split=0.111,
            device=device,
            use_soft_labels=True,      # one-hot targets, same soft CE
            drop_missing_flag=False,
            add_image_prefix=False,
        )

        avg_loss, acc = evaluate_on_test(
            cifar_maj_model,
            device=device,
            labels_csv="csv_files/cifar10h_soft_test.csv",  # still evaluate vs human soft labels
            image_root="cifar_images",
            batch_size=128,
            use_soft_labels=True,
            drop_missing_flag=False,
            add_image_prefix=False,
        )

        cifar_maj_results.append({
            "run": run + 1,
            "test_loss": avg_loss,
            "test_acc": acc,
            "label_type": "majority",
            "dataset": "cifar10h",
        })

    # Save majority CIFAR results to CSV
    cifar_maj_df = pd.DataFrame(cifar_maj_results)
    cifar_maj_df.to_csv("csv_files/cifar10h_majority_runs.csv", index=False)
    print("\nSaved majority-vote CIFAR-10H run results to csv_files/cifar10h_majority_runs.csv")

    # ---------------------------------------------------
    # 2) ROAD DATASET: soft-label vs majority (single run each)
    # ---------------------------------------------------
    print("Now running soft-label model on ROAD dataset...")
    CLASS_NAMES = ["clear", "wet", "slush", "snow"]  # ensure correct for road

    # train and test soft labels
    road_soft_model = train_soft_label_cnn(
        labels_csv="soft_master.csv",
        image_root="udot-labeling-images/images",
        num_epochs=15,
        batch_size=16,
        lr=1e-4,
        device=device,
        use_soft_labels=True,
        drop_missing_flag=True,
        add_image_prefix=True,
    )

    # AFTER training, evaluate on your YOLO-based test set
    evaluate_on_test(
        road_soft_model,
        device=device,
        labels_csv="csv_files/test_master.csv",
        image_root="csv_files/test_images",
        batch_size=16,
        use_soft_labels=True,
        drop_missing_flag=False,
        add_image_prefix=False,
    )

    print("Now running majority-vote model on ROAD dataset...")

    # Here majority_master.csv is already one-hot, but we still treat it as "soft"
    road_maj_model = train_soft_label_cnn(
        labels_csv="majority_master.csv",
        image_root="udot-labeling-images/images",
        num_epochs=10,
        batch_size=16,
        lr=1e-4,
        device=device,
        use_soft_labels=True,      # still soft CE, but targets are one-hot
        drop_missing_flag=True,
        add_image_prefix=True,
    )

    evaluate_on_test(
        road_maj_model,
        device=device,
        labels_csv="csv_files/test_master.csv",
        image_root="csv_files/test_images",
        batch_size=16,
        use_soft_labels=True,
        drop_missing_flag=False,
        add_image_prefix=False,
    )