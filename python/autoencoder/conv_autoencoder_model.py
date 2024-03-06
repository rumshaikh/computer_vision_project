import os
import torch
from torch import nn, device
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import read_image
from torchvision.transforms import ToPILImage, Grayscale, ToTensor
from torch.optim import Adam
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torchvision.utils import save_image


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 1, kernel_size=5, stride=4, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # save_image(x,"/home/eram/Workspaces/jku/computer_vision_project/from-dataset/x.png")
        # x = torch.cat((x1, x2, x3), dim=1)
        # Encoder
        x1 = F.relu(self.encoder(x))
        x2 = F.relu(self.encoder(x1))
        x3 = F.relu(self.encoder(x2))
        x4 = self.encoder(x3)

        # Decoder
        x = F.relu(self.decoder(x4))
        x = self.decoder(x)
        save_image(x,"/home/eram/Workspaces/jku/computer_vision_project/from-dataset/output.png")
        return x


class IntegralImagesDataset(Dataset):
    def __init__(
        self, integrals_dir_0, integrals_dir_1, integrals_dir_2, gt_dir, transform=None
    ):
        self.integrals_dir_0 = integrals_dir_0
        self.integrals_dir_1 = integrals_dir_1
        self.integrals_dir_2 = integrals_dir_2
        self.gt_dir = gt_dir
        self.transform = transform

        self.integrals_files_0 = sorted(os.listdir(integrals_dir_0))
        self.integrals_files_1 = sorted(os.listdir(integrals_dir_1))
        self.integrals_files_2 = sorted(os.listdir(integrals_dir_2))
        self.gt_files = sorted(os.listdir(gt_dir))

    def __len__(self):
        return len(self.integrals_files_0)

    def __getitem__(self, idx):
        integral_path_0 = os.path.join(
            self.integrals_dir_0, self.integrals_files_0[idx]
        )
        integral_path_1 = os.path.join(
            self.integrals_dir_1, self.integrals_files_1[idx]
        )
        integral_path_2 = os.path.join(
            self.integrals_dir_2, self.integrals_files_2[idx]
        )
        gt_path = os.path.join(self.gt_dir, self.gt_files[idx])

        integral_image_0 = read_image(integral_path_0)
        integral_image_1 = read_image(integral_path_1)
        integral_image_2 = read_image(integral_path_2)
        gt_image = read_image(gt_path)

        # # integral_image= (integral_image_0 + integral_image_1 + integral_image_2)/3
        # integral_image = torch.maximum(
        #     torch.maximum(integral_image_0, integral_image_1), integral_image_2
        # )

        to_pil_image = ToPILImage()
        to_grayscale = Grayscale()
        to_tensor = ToTensor()

        # ToPILImage() transform to the Tensor returned by read_image(), converts the image to grayscale, converts the grayscale image back to a Tensor, and then applies the rest of the transforms.
        if self.transform:
            integral_image = torch.cat((integral_image_0,integral_image_1,integral_image_2),dim=0)
            gt_image = self.transform(to_tensor(to_grayscale(to_pil_image(gt_image))))

        return integral_image, gt_image


def train_model(
    model: ConvAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion,
    optimizer: Adam,
    num_epochs: int,
    execution_device: device,
):
    train_losses = []
    val_losses = []
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(execution_device).float()
            targets = targets.to(execution_device).float()
            optimizer.zero_grad()
            outputs = model(inputs)
            t_loss = criterion(outputs, targets)
            t_loss.backward()
            optimizer.step()
            train_loss += t_loss.item()
        train_losses.append(train_loss / len(train_loader))

        # Validation loss
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(execution_device).float()
                targets = targets.to(execution_device).float()
                outputs = model(inputs)
                v_loss = criterion(outputs,targets)
                val_loss += v_loss.item()
        val_losses.append(val_loss / len(val_loader))

        print(
            f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}"
        )

    print("Training complete")
    model.eval()
    torch.save(model.state_dict(), "model.pth")
    return model, train_losses, val_losses


def get_execution_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA is available! Training on GPU.")
    else:
        device = torch.device("cpu")
        print("CUDA is not available. Training on CPU.")
    return device


def get_hyperparameters():
    batch_size = 1
    learning_rate = 1e-2
    print(f"Learning Rate = {learning_rate}")
    num_epochs = 5
    weight_decay = 1e-3
    print(f"Weight Decay = {weight_decay}")
    return batch_size, learning_rate, num_epochs, weight_decay


def generate_train_val_data_loaders(batch_size):
    train_dataset = IntegralImagesDataset(
        integrals_dir_0=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_0",
        integrals_dir_1=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_-0.9",
        integrals_dir_2=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_-1.8",
        gt_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content/gt/train",
        transform=transforms.Compose(
            [transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]
        ),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    val_dataset = IntegralImagesDataset(
        integrals_dir_0=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_0",
        integrals_dir_1=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_-0.9",
        integrals_dir_2=r"/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_-1.8",
        gt_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content/gt/val",
        transform=transforms.Compose(
            [transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]
        ),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def initialize_model_for_training(device, learning_rate, weight_decay):
    model = ConvAutoencoder()
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()

    optimizer = Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    return model, criterion, optimizer


def visualize_results(device, model, num_epochs, train_losses, val_loader, val_losses):
    dataiter = iter(val_loader)
    images, labels = next(dataiter)
    images = images.to(device).float()
    output = model(images)

    output = output.view(16, 1, 512, 512)
    output = output.detach().cpu().numpy()

    # fig, axes = plt.subplots(nrows=2, ncols=10, sharex=True, sharey=True, figsize=(25,4))
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, num_epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, num_epochs + 1), val_losses, label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()
    ###########################
    gt_images = labels.numpy()
    fig, axes = plt.subplots(
        nrows=2, ncols=10, sharex=True, sharey=True, figsize=(25, 4)
    )

    # original images on top row, reconstructed on bottom
    for images, row in zip([output, gt_images], axes):
        for img, ax in zip(images, row):
            if torch.is_tensor(img):
                img = img.cpu().numpy()

            # Transpose the image data to (height, width, channels)
            img_transposed = np.transpose(img, (1, 2, 0))

            if img_transposed.shape[2] > 1:
                img_transposed = img_transposed[:, :, 0]

            ax.imshow(img_transposed, cmap="gray")
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
    plt.show()


def main():
    # Check if CUDA is available and set PyTorch to use GPU or CPU accordingly
    device = get_execution_device()

    # Hyperparameters
    batch_size, learning_rate, num_epochs, weight_decay = get_hyperparameters()

    # Data loaders
    train_loader, val_loader = generate_train_val_data_loaders(batch_size)

    # Model, criterion, and optimizer
    model, criterion, optimizer = initialize_model_for_training(
        device, learning_rate, weight_decay
    )

    # Train the model
    
    model, train_losses, val_losses = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        num_epochs,
        execution_device=device,
    )

    # Visualize some results
    visualize_results(device, model, num_epochs, train_losses, val_loader, val_losses)


main()
