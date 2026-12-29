import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models import CustomCNN
from preprocessing.dataset import SignDataset



train_loader = DataLoader(SignDataset("train"), batch_size=64, shuffle=True)
val_loader = DataLoader(SignDataset("val"), batch_size=64)

model = CustomCNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

epochs = 10

best_vloss = 1_000_000.

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0

    # train
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(train_loader)
    accuracy = correct / len(train_loader.dataset)

    # validate
    model.eval()
    running_vloss = 0.0
    vcorrect = 0

    with torch.no_grad():
        for vinputs, vlabels in val_loader:
            voutputs = model(vinputs)
            vloss = criterion(voutputs, vlabels)
            running_vloss += vloss.item()

            _, vpredicted = torch.max(voutputs, 1)
            vcorrect += (vpredicted == vlabels).sum().item()

    avg_vloss = running_vloss / len(val_loader)
    vaccuracy = vcorrect / len(val_loader.dataset)

    print(f"Epoch {epoch + 1}: train loss {avg_loss:.3f}, validation loss {avg_vloss:.3f}, train accuracy {accuracy:.3f}, validation accuracy {vaccuracy:.3f}")

    train_losses.append(avg_loss)
    val_losses.append(avg_vloss)
    train_accuracies.append(accuracy)
    val_accuracies.append(vaccuracy)

    # choose based on validation loss, to avoid saving an overfitted model
    if avg_vloss < best_vloss:
        best_vloss = avg_vloss
        torch.save(model.state_dict(), "cnn.pth")


epoch_numbers = range(1, epochs + 1)

plt.figure(figsize=(8, 5))
plt.plot(epoch_numbers, train_losses, marker="o", label="Training")
plt.plot(epoch_numbers, val_losses, marker="s", label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN loss")
plt.grid(True)
plt.legend()
plt.savefig("cnn_loss.png")

plt.figure(figsize=(8, 5))
plt.plot(epoch_numbers, train_accuracies, marker="o", label="Training")
plt.plot(epoch_numbers, val_accuracies, marker="s", label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN accuracy")
plt.grid(True)
plt.legend()
plt.savefig("cnn_accuracy.png")
