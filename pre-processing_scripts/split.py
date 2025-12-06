# split_last_1000.py
import pandas as pd
from maj_vote import make_majority_vote_csv  # reuse your function

SOFT_IN = "csv_files/cifar10h_soft_labels.csv"

TEST_SIZE = 1000  # last 1000 rows

def main():
    df = pd.read_csv(SOFT_IN)
    n = len(df)

    if n < TEST_SIZE:
        raise ValueError(f"CSV only has {n} rows, need at least {TEST_SIZE}")

    df_trainval = df.iloc[:n - TEST_SIZE].reset_index(drop=True)
    df_test     = df.iloc[n - TEST_SIZE:].reset_index(drop=True)

    df_trainval.to_csv("cifar10h_soft_trainval.csv", index=False)
    df_test.to_csv("cifar10h_soft_test.csv", index=False)

    print(f"Split complete!")
    print(f"Train/Val: {len(df_trainval)} rows")
    print(f"Test:      {len(df_test)} rows")

    # Make majority vote versions
    make_majority_csv(
        in_csv="cifar10h_soft_trainval.csv",
        out_csv="cifar10h_majority_trainval.csv",
    )
    make_majority_csv(
        in_csv="cifar10h_soft_test.csv",
        out_csv="cifar10h_majority_test.csv",
    )

if __name__ == "__main__":
    main()
