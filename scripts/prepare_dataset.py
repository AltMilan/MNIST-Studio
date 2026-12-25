
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Create dataset directory
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

# 2. Download/load MNIST dataset
print("Loading MNIST dataset...")

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

# 3. Display dataset information
print("\nDataset Information")
print("-------------------")
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Testing images:", x_test.shape)
print("Testing labels:", y_test.shape)

# 4. Convert images into flattened pixel arrays
x_train_flat = x_train.reshape(x_train.shape[0], -1)
x_test_flat = x_test.reshape(x_test.shape[0], -1)

# 5. Add labels as the first column
train_data = np.column_stack((y_train, x_train_flat))
test_data = np.column_stack((y_test, x_test_flat))

# 6. Create column names
columns = ["label"] + [
    f"pixel_{i}" for i in range(784)
]

# 7. Save training and testing datasets
train_df = pd.DataFrame(train_data, columns=columns)
test_df = pd.DataFrame(test_data, columns=columns)

train_df.to_csv(
    DATASET_DIR / "mnist_train.csv",
    index=False
)

test_df.to_csv(
    DATASET_DIR / "mnist_test.csv",
    index=False
)

print("\nCSV datasets saved successfully!")

# 8. Visualize sample images
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig(DATASET_DIR / "mnist_samples.png")
plt.show()

print("\nDataset preparation completed!")
