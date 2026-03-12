import os

# PyTorch core library
import torch
import torch.nn as nn
import torch.optim as optim

# Utilities for loading data in batches
from torch.utils.data import DataLoader

# torchvision contains standard vision datasets and transforms
from torchvision import datasets, transforms


# ------------------------------
# 1. Choose the device
# ------------------------------
# This is one of the most important PyTorch patterns.
#
# If a GPU is available in the current session, we want to use it.
# Otherwise, we fall back to CPU.
#
# This is why the exact same script can run:
# - on your client shell (CPU only)
# - in a GPU interactive session
# - in a GPU batch job
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------
# 2. Print some startup info
# ------------------------------
# These prints are very useful for debugging.
# They let you see in the log:
# - which PyTorch version is being used
# - whether CUDA is available
# - which device the run is using
print("=" * 60)
print("Starting training script")
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Using device:", device)

# If a GPU is available, also print its name.
# This helps later when you compare runs across different hardware.
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
print("=" * 60)


# ------------------------------
# 3. Set some hyperparameters
# ------------------------------
# Hyperparameters are settings chosen by us before training starts.
# They are not learned by gradient descent.
#
# For this first project, we keep them simple and explicit.
batch_size = 64
learning_rate = 1e-3
num_epochs = 5

# We will save outputs here.
# exist_ok=True means Python will not crash if the folder already exists.
os.makedirs("outputs", exist_ok=True)
os.makedirs("data", exist_ok=True)


# ------------------------------
# 4. Define data transforms
# ------------------------------
# Fashion-MNIST images are grayscale 28x28 images.
#
# transforms.ToTensor():
# - converts a PIL image or NumPy array into a PyTorch tensor
# - rescales pixel values from [0, 255] to [0, 1]
#
# For the first project, that is enough.
transform = transforms.ToTensor()


# ------------------------------
# 5. Download / load the dataset
# ------------------------------
# We create two datasets:
# - training dataset
# - test dataset
#
# root="data" means the files will be stored inside the data/ folder.
# train=True gives the training split.
# train=False gives the test split.
# download=True tells torchvision to download the dataset if it is not already present.
train_dataset = datasets.FashionMNIST(
    root="data",
    train=True,
    transform=transform,
    download=True,
)

test_dataset = datasets.FashionMNIST(
    root="data",
    train=False,
    transform=transform,
    download=True,
)


# ------------------------------
# 6. Wrap the datasets in DataLoaders
# ------------------------------
# A DataLoader is what actually feeds data to the model in mini-batches.
#
# Why use mini-batches?
# - faster than using one image at a time
# - uses vectorized operations
# - standard practice in deep learning
#
# shuffle=True for training:
# - randomly changes the order each epoch
# - helps training
#
# shuffle=False for testing:
# - order does not matter for evaluation
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
)


# ------------------------------
# 7. Define the neural network
# ------------------------------
# We create a simple fully connected network first.
#
# Fashion-MNIST images are 28x28 = 784 pixels.
# Since this is an MLP (not a CNN yet), we will flatten each image
# into a vector of length 784.
#
# Architecture:
# input (784)
# -> hidden layer (128)
# -> ReLU
# -> hidden layer (64)
# -> ReLU
# -> output layer (10 classes)
#
# The 10 outputs correspond to the 10 Fashion-MNIST classes.
class SimpleNN(nn.Module):
    def __init__(self):
        # super().__init__() initializes the parent nn.Module class.
        # This is required when defining custom models in PyTorch.
        super().__init__()

        # nn.Flatten turns an image tensor of shape [batch, 1, 28, 28]
        # into shape [batch, 784].
        self.flatten = nn.Flatten()

        # Define the stack of linear layers and activations.
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 128),  # first fully connected layer
            nn.ReLU(),                # nonlinearity
            nn.Linear(128, 64),       # second fully connected layer
            nn.ReLU(),                # nonlinearity
            nn.Linear(64, 10)         # final layer outputs 10 class scores
        )

    def forward(self, x):
        # x arrives as [batch_size, 1, 28, 28]
        x = self.flatten(x)   # now [batch_size, 784]
        x = self.network(x)   # now [batch_size, 10]
        return x


# ------------------------------
# 8. Create the model and move it to the device
# ------------------------------
# This is another key PyTorch idea:
# model.to(device)
#
# If device = "cuda", model parameters are moved to GPU memory.
# If device = "cpu", they stay in system memory.
model = SimpleNN().to(device)


# ------------------------------
# 9. Define the loss function
# ------------------------------
# For multi-class classification, CrossEntropyLoss is standard.
#
# Important detail:
# CrossEntropyLoss expects:
# - raw output scores (logits) from the model
# - integer class labels
#
# So we DO NOT manually apply softmax in the model.
criterion = nn.CrossEntropyLoss()


# ------------------------------
# 10. Define the optimizer
# ------------------------------
# The optimizer is what updates the model parameters using gradients.
#
# Adam is a common, strong default choice for beginner projects.
optimizer = optim.Adam(model.parameters(), lr=learning_rate)


# ------------------------------
# 11. Define the training function
# ------------------------------
# This function runs ONE full pass over the training data.
# That full pass is called an epoch.
def train_one_epoch(model, loader, criterion, optimizer, device):
    # model.train() puts the model in training mode.
    #
    # This matters for layers like dropout or batchnorm.
    # Even though our current model does not use them, it is good practice.
    model.train()

    # We will accumulate total loss and total correct predictions
    # so we can compute average metrics at the end.
    running_loss = 0.0
    correct = 0
    total = 0

    # Loop over mini-batches from the DataLoader
    for images, labels in loader:
        # Move the current batch to the chosen device
        images = images.to(device)
        labels = labels.to(device)

        # Zero out old gradients from the previous step.
        # If we do not do this, gradients would accumulate.
        optimizer.zero_grad()

        # Forward pass:
        # send the input through the model to get output scores
        outputs = model(images)

        # Compute the loss comparing model outputs to true labels
        loss = criterion(outputs, labels)

        # Backward pass:
        # compute gradients of the loss with respect to model parameters
        loss.backward()

        # Optimizer step:
        # update model parameters using the gradients
        optimizer.step()

        # Keep track of batch loss
        running_loss += loss.item() * images.size(0)

        # Get predicted class by taking the index of the largest output score
        _, predicted = torch.max(outputs, dim=1)

        # Update accuracy counters
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # Average loss over all training examples
    epoch_loss = running_loss / total

    # Fraction of correct predictions
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ------------------------------
# 12. Define the evaluation function
# ------------------------------
# This is similar to training, but with two big differences:
#
# 1. model.eval() switches to evaluation mode
# 2. torch.no_grad() disables gradient computation
#
# Why disable gradients during evaluation?
# - saves memory
# - speeds things up
# - we are not updating parameters anyway
def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ------------------------------
# 13. Main training loop
# ------------------------------
# We repeat:
# - one training epoch
# - one evaluation pass
# for num_epochs times.
print("Beginning training...\n")

for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    test_loss, test_acc = evaluate(
        model, test_loader, criterion, device
    )

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Acc: {train_acc:.4f} "
        f"| Test Loss: {test_loss:.4f} "
        f"| Test Acc: {test_acc:.4f}"
    )


# ------------------------------
# 14. Save the trained model
# ------------------------------
# We save only the model parameters (state_dict), which is standard PyTorch practice.
#
# This file can later be loaded for evaluation or continued training.
save_path = "outputs/fashion_mnist_mlp.pt"
torch.save(model.state_dict(), save_path)

print("\nTraining complete.")
print("Model saved to:", save_path)
