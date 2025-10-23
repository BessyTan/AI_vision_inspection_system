import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms, models, datasets

class MixedDataset(Dataset):
    def __init__(self, defect_ds, no_defect_ds):
        self.defect_ds = defect_ds
        self.no_defect_ds = no_defect_ds
        self.len_defect = len(defect_ds)
        self.len_no_defect = len(no_defect_ds)
        self.total_len = self.len_defect + self.len_no_defect

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < self.len_defect:
            img, _ = self.defect_ds[idx]
            label = 1
        else:
            img, _ = self.no_defect_ds[idx - self.len_defect]
            label = 0
        return img, label

def main():
    # Hyperparameters
    batch_size = 32
    epochs = 10
    learning_rate = 1e-4
    data_dir = 'data/train'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transforms
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    # Load defect datasets
    real_defect_dir = os.path.join(data_dir, 'defect')
    synthetic_defect_dir = os.path.join(data_dir, 'defect_synthetic')
    no_defect_dir = os.path.join(data_dir, 'no_defect')

    real_defect_ds = datasets.ImageFolder(real_defect_dir, transform=train_transforms)
    synthetic_defect_ds = datasets.ImageFolder(synthetic_defect_dir, transform=train_transforms)
    no_defect_ds = datasets.ImageFolder(no_defect_dir, transform=train_transforms)

    # Combine real + synthetic defect datasets
    combined_defect_ds = ConcatDataset([real_defect_ds, synthetic_defect_ds])

    # Create mixed dataset with labels
    train_dataset = MixedDataset(combined_defect_ds, no_defect_ds)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Validation dataset - can be a smaller subset of real data or a separate folder
    val_dir = 'data/val'
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Model setup
    model = models.resnet18(pretrained=True)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)  # 2 classes: defect, no defect

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f} Val Acc: {val_acc:.4f}")

    # Save model weights
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/defect_detection_model.pth')
    print("Training complete. Model saved to models/defect_detection_model.pth")

if __name__ == '__main__':
    main()
