
import os
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from model import TrafficSignCNN


IMAGE_SIZE = 64
BATCH_SIZE = 64
NUM_CLASSES = 43


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cpu":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")

    print("Using device:", device)

    # Preprocessing
    test_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    # Load test dataset
    test_data = datasets.GTSRB(
        root="data",
        split="test",
        download=True,
        transform=test_transform
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load trained model
    model = TrafficSignCNN(
        num_classes=NUM_CLASSES
    ).to(device)

    model.load_state_dict(
        torch.load(
            "models/best_model.pth",
            map_location=device
        )
    )

    model.eval()

    all_predictions = []
    all_labels = []

    # Testing
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    # Calculate accuracy
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

    # Classification report
    report = classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    os.makedirs("plots", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Save report
    with open(
        "results/classification_report.txt",
        "w"
    ) as file:

        file.write(
            f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
        )

        file.write(report)

    # Confusion matrix
    matrix = confusion_matrix(
        all_labels,
        all_predictions
    )

    fig, ax = plt.subplots(figsize=(16, 16))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title("GTSRB Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        "plots/confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # Accuracy for each class
    class_correct = np.zeros(NUM_CLASSES)
    class_total = np.zeros(NUM_CLASSES)

    for label, prediction in zip(
        all_labels,
        all_predictions
    ):

        class_total[label] += 1

        if label == prediction:
            class_correct[label] += 1

    class_accuracy = (
        class_correct / np.maximum(class_total, 1)
    )

    plt.figure(figsize=(14, 5))

    plt.bar(
        range(NUM_CLASSES),
        class_accuracy * 100
    )

    plt.xlabel("Traffic Sign Class")
    plt.ylabel("Accuracy (%)")

    plt.title("Accuracy for Each Traffic Sign Class")

    plt.xticks(range(NUM_CLASSES))

    plt.ylim(0, 105)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "plots/class_accuracy.png",
        dpi=200
    )

    plt.close()

    print("\nEvaluation completed!")

    print("Results saved in results/")

    print("Graphs saved in plots/")


if __name__ == "__main__":
    main()
