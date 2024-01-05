import os
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import read_image
from torchvision.transforms import ToPILImage, Grayscale, ToTensor
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Check if CUDA is available and set PyTorch to use GPU or CPU accordingly
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("CUDA is available! Training on GPU.")
else:
    device = torch.device("cpu")
    print("CUDA is not available. Training on CPU.")

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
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
            nn.ConvTranspose2d(64, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            # nn.BatchNorm2d(32),
            # nn.ReLU(),
            # nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Encoder
        x1 = F.relu(self.encoder[0](x))
        x2 = F.relu(self.encoder[1](x1))
        x3 = F.relu(self.encoder[2](x2))
        x4 = F.relu(self.encoder[3](x3))
        x5 = self.encoder[4](x4)

        # Decoder
        x = F.relu(self.decoder[0](x5))
        x = F.relu(self.decoder[1](x))
        x = F.relu(self.decoder[2](x))
        x = F.relu(self.decoder[3](x))
        x = self.decoder[4](x)

        return x

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    for epoch in range(num_epochs):
        model.train()
        for inputs, _ in train_loader:
            inputs = inputs.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, inputs)
            loss.backward()
            optimizer.step()

        # Validation loss
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, _ in val_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, inputs).item()
        val_loss /= len(val_loader)
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss:.4f}')

    print('Training complete')
    model.eval()
    torch.save(model.state_dict(),'model.pth')
    return model


def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    plt.imshow(inp, cmap='gray')
    if title is not None:
        plt.title(title)
    plt.pause(0.001)

# Hyperparameters
batch_size = 16
learning_rate = 1e-3

class IntegralImagesDataset(Dataset):
    def __init__(self, integrals_dir, gt_dir, transform=None):
        self.integrals_dir = integrals_dir
        self.gt_dir = gt_dir
        self.transform = transform

        self.integrals_files = sorted(os.listdir(integrals_dir))
        self.gt_files = sorted(os.listdir(gt_dir))

    def __len__(self):
        return len(self.integrals_files)

    def __getitem__(self, idx):
        integral_path = os.path.join(self.integrals_dir, self.integrals_files[idx])
        gt_path = os.path.join(self.gt_dir, self.gt_files[idx])

        integral_image = read_image(integral_path)
        gt_image = read_image(gt_path)

        to_pil_image = ToPILImage()
        to_grayscale = Grayscale()
        to_tensor = ToTensor()

        #ToPILImage() transform to the Tensor returned by read_image(), converts the image to grayscale, converts the grayscale image back to a Tensor, and then applies the rest of the transforms.
        if self.transform:
            integral_image = self.transform(to_tensor(to_grayscale(to_pil_image(integral_image))))
            gt_image = self.transform(to_tensor(to_grayscale(to_pil_image(gt_image))))

        return integral_image, gt_image

# Data loaders
train_dataset = IntegralImagesDataset(integrals_dir='/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train', gt_dir='/home/eram/Workspaces/jku/computer_vision_project/content/gt/train', transform=transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

val_dataset = IntegralImagesDataset(integrals_dir='/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val', gt_dir='/home/eram/Workspaces/jku/computer_vision_project/content/gt/val', transform=transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]))
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Model, criterion, and optimizer
model = ConvAutoencoder()
model = model.to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Train the model
model = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100)

# Visualize some results
dataiter = iter(val_loader)
images, labels = next(dataiter)
images = images.to(device)
output = model(images)

output = output.view(16, 1, 512, 512)
output = output.detach().cpu().numpy()

fig, axes = plt.subplots(nrows=2, ncols=10, sharex=True, sharey=True, figsize=(25,4))

# original images on top row, reconstructed on bottom
for images, row in zip([images, output], axes):
    for img, ax in zip(images, row):
        if torch.is_tensor(img):
            img = img.cpu().numpy()
        img_squeezed = np.squeeze(img[0, :, :])
        ax.imshow(img_squeezed, cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

plt.show()