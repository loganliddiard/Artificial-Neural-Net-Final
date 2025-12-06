import pandas as pd
import matplotlib.pyplot as plt

# ----- Load CSVs -----
soft_df = pd.read_csv("results/cifar10h_soft_runs.csv")
entropy_df = pd.read_csv("results/cifar10h_soft_entropy_runs.csv")
majority_df = pd.read_csv("results/cifar10h_majority_runs.csv")

#soft_df = pd.read_csv("results/udot_soft_results_runs.csv")
#entropy_df = pd.read_csv("results/udot_soft_ent_results_runs.csv")
#majority_df = pd.read_csv("results/udot_maj_results_runs.csv")

print(f" soft avg acc    :{soft_df["test_acc"].mean()}")
print(f" soft avg loss   :{soft_df["test_loss"].mean()}")
print(f" entropy avg acc :{entropy_df["test_acc"].mean()}")
print(f" entropy avg loss:{entropy_df["test_loss"].mean()}")
print(f" maj avg acc     :{majority_df["test_acc"].mean()}")
print(f" maj avg loss    :{majority_df["test_loss"].mean()}")


# Add label_type if missing (sometimes csvs already include it)
soft_df["label_type"] = "soft"
entropy_df["label_type"] = "entropy"
majority_df["label_type"] = "majority"


all_df = pd.concat([majority_df,soft_df, entropy_df], ignore_index=True)

# ================
#  PLOT 1: test_acc
# ================
acc_data = [
    all_df.loc[all_df.label_type == "majority",  "test_acc"],
    all_df.loc[all_df.label_type == "soft",      "test_acc"],
    all_df.loc[all_df.label_type == "entropy",   "test_acc"],
    
]

plt.figure()
boxplot = plt.boxplot(acc_data, labels=["majority", "entropy", "soft"])

plt.title("Test Accuracy Comparison CIFAR 10H")
plt.ylabel("Accuracy")
plt.xlabel("Method")
plt.savefig("plot_1")
plt.show()

# ================
#  PLOT 2: test_loss
# ================
loss_data = [
    all_df.loc[all_df.label_type == "majority",  "test_loss"],
    all_df.loc[all_df.label_type == "soft",      "test_loss"],
    all_df.loc[all_df.label_type == "entropy",   "test_loss"],
]

plt.figure()
boxplot = plt.boxplot(loss_data, labels=["majority", "entropy", "soft"])

plt.title("Test Loss Comparison CIFAR 10H")
plt.ylabel("Loss")
plt.xlabel("Method")
plt.savefig("plot_2")
plt.show()

