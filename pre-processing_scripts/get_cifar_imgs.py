
from torchvision.datasets import CIFAR10
import os

dataset = CIFAR10(root="cifar_data", train=False, download=True)

os.makedirs("cifar_images", exist_ok=True)

for idx, (img, label) in enumerate(dataset):
    img.save(f"cifar_images/{idx}.png")