
import os
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split

from model import TrafficSignCNN


# Configuration
SEED = 42
DATA_DIR = "data"
IMAGE_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
NUM_CLASSES = 43


# Set random seed
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# Select available device
def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# Image transformations
def get_transforms():

    train_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomRotation(10),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    val_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    return train_transform, val_transform


# Load dataset and create DataLoaders
def make_dataloaders():

    train_transform, val_transform = get_transforms()

    train_data = datasets.GTSRB(
        root=DATA_DIR,
        split="train",
        download=True,
        transform=train_transform
    )

    val_data = datasets.GTSRB(
        root=DATA_DIR,
        split="train",
        download=False,
        transform=val_transform
    )

    indices = np.arange(len(train_data))

    labels = np.array([
        sample[1] for sample in train_data._samples
    ])

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=SEED,
        stratify=labels
    )

    train_subset = Subset(train_data, train_indices)

    val_subset = Subset(val_data, val_indices)

    # Balance sampling between classes
    train_labels = labels[train_indices]

    class_counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES
    )

    class_weights = 1.0 / np.maximum(class_counts, 1)

    sample_weights = class_weights[train_labels]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


# Train or validate for one epoch
def run_epoch(model, loader, criterion, optimizer, device, training):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total

    accuracy = correct / total

    return average_loss, accuracy


# Plot training and validation curves
def save_curves(history):

    os.makedirs("plots", exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "plots/training_curves.png",
        dpi=200
    )

    plt.close()


# Main training function
def main():

    set_seed()

    device = get_device()

    print("Using device:", device)

    train_loader, val_loader = make_dataloaders()

    model = TrafficSignCNN(
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    best_accuracy = 0

    patience = 5

    no_improvement = 0

    os.makedirs("models", exist_ok=True)

    # Training loop
    for epoch in range(EPOCHS):

        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            True
        )

        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            False
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        scheduler.step(val_accuracy)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

        print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
        print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

        # Save best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            no_improvement = 0

            torch.save(
                model.state_dict(),
                "models/best_model.pth"
            )

            print("Best model saved!")

        else:

            no_improvement += 1

        # Early stopping
        if no_improvement >= patience:

            print("Early stopping activated.")

            break

    save_curves(history)

    print("\nTraining completed!")

    print(
        f"Best Validation Accuracy: {best_accuracy * 100:.2f}%"
    )

    print("Training curves saved in plots/")


if __name__ == "__main__":
    main()
