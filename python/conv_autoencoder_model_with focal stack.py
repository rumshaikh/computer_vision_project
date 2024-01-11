import os
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import read_image
from torchvision.transforms import ToPILImage, Grayscale, ToTensor
import numpy as np
import matplotlib.pyplot as plt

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
       self.encoder1 = nn.Sequential(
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
       self.encoder2 = nn.Sequential(*self.encoder1)
       self.encoder3 = nn.Sequential(*self.encoder1)

       self.decoder1 = nn.Sequential(
           nn.ConvTranspose2d(64, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
           nn.BatchNorm2d(64),
           nn.ReLU(),
           nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
           nn.BatchNorm2d(32),
           nn.ReLU(),
           nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
           nn.Sigmoid(),
       )
       self.decoder2 = nn.Sequential(*self.decoder1)
       self.decoder3 = nn.Sequential(*self.decoder1)

    def forward(self, x):
        # Encoder
        x1 = self.encoder1(x[:, 0, :, :])
        x2 = self.encoder2(x[:, 1, :, :])
        x3 = self.encoder3(x[:, 2, :, :])
        # Decoder
        x1 = self.decoder1(x1) 
        x2 = self.decoder2(x2) 
        x3 = self.decoder3(x3) 

        # Concatenate along the channel dimension
        x = torch.cat((x1, x2, x3), dim=1)

        # Take the mean along the channel dimension
        x = torch.mean(x, dim=1, keepdim=True)

        return x

    # def __init__(self):
    #     super(ConvAutoencoder, self).__init__()
    #     self.encoder = nn.Sequential(
    #         nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
    #         nn.BatchNorm2d(32),
    #         nn.ReLU(),
    #         nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
    #         nn.BatchNorm2d(64),
    #         nn.ReLU(),
    #         nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
    #         nn.BatchNorm2d(64),
    #         nn.ReLU(),
    #     )
    #     self.decoder = nn.Sequential(
    #         nn.ConvTranspose2d(64, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
    #         nn.BatchNorm2d(64),
    #         nn.ReLU(),
    #         nn.ConvTranspose2d(64, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
    #         # nn.BatchNorm2d(32),
    #         # nn.ReLU(),
    #         # nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
    #         nn.Sigmoid(),
    #     )

    # def forward(self, x):

    #     # Encoder
    #     x1 = F.relu(self.encoder[0](x))
    #     x2 = F.relu(self.encoder[1](x1))
    #     x3 = F.relu(self.encoder[2](x2))
    #     x4 = F.relu(self.encoder[3](x3))
    #     x5 = self.encoder[4](x4)

    #     # Decoder
    #     x = F.relu(self.decoder[0](x5))
    #     x = F.relu(self.decoder[1](x))
    #     x = F.relu(self.decoder[2](x))
    #     x = F.relu(self.decoder[3](x))
    #     x = self.decoder[4](x)

    #     return x

def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100):
    train_losses = []
    val_losses = []
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for inputs, targets in train_loader:
            inputs = inputs.to(device, dtype=torch.float32)
            targets = targets.to(device, dtype=torch.float32)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        # Validation loss
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, dtype=torch.float32)
                targets = targets.to(device, dtype=torch.float32)
                outputs = model(inputs)
                val_loss += criterion(outputs, targets).item()
        val_losses.append(val_loss/len(val_loader))

        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss:.4f}')

    print('Training complete')
    model.eval()
    torch.save(model.state_dict(),'model.pth')
    return model, train_losses, val_losses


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
    def __init__(self, integrals_dir_0, integrals_dir_1,integrals_dir_2, gt_dir, transform=None):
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
        return len(self.gt_files)

    def __getitem__(self, idx):
        #print('index number:',idx)
        integral_path_0 = os.path.join(self.integrals_dir_0, self.integrals_files_0[idx])
        integral_path_1 = os.path.join(self.integrals_dir_1, self.integrals_files_1[idx])
        integral_path_2 = os.path.join(self.integrals_dir_2, self.integrals_files_2[idx])
        gt_path = os.path.join(self.gt_dir, self.gt_files[idx])

        integral_image_0 = read_image(integral_path_0)
        integral_image_1 = read_image(integral_path_1)
        integral_image_2 = read_image(integral_path_2)
        gt_image = read_image(gt_path)

        to_pil_image = ToPILImage()
        to_grayscale = Grayscale()
        to_tensor = ToTensor()

        #ToPILImage() transform to the Tensor returned by read_image(), converts the image to grayscale, converts the grayscale image back to a Tensor, and then applies the rest of the transforms.
        if self.transform:
            integral_image = torch.stack((integral_image_0,integral_image_1,integral_image_2)) #self.transform(to_tensor(to_grayscale(to_pil_image(integral_image))))
            gt_image = self.transform(to_tensor(to_grayscale(to_pil_image(gt_image))))

        return integral_image, gt_image 

# Data loaders
train_dataset = IntegralImagesDataset(integrals_dir_0=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_0',integrals_dir_1=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_-0.9',integrals_dir_2=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/train/integrals_plane_-1.8', gt_dir=r'/home/eram/Workspaces/jku/computer_vision_project/content/gt/train', transform=transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]))
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# for testing purposes the same as the train dataset. Needs to be replaced by other directories after code runns. 
val_dataset = IntegralImagesDataset(integrals_dir_0=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_0',integrals_dir_1=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_-0.9',integrals_dir_2=r'/home/eram/Workspaces/jku/computer_vision_project/content/integrals/val/integrals_plane_-1.8', gt_dir=r'/home/eram/Workspaces/jku/computer_vision_project/content/gt/val', transform=transforms.Compose([transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]))
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Model, criterion, and optimizer
model = ConvAutoencoder()
model = model.to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Train the model
num_epochs = 100
model, train_losses, val_losses = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=num_epochs)

plt.figure(figsize=(12, 6))
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss')
plt.plot(range(1, num_epochs + 1), val_losses, label='Val Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Visualize some results
dataiter = iter(val_loader)
images, labels = next(dataiter)
images = images.to(device,dtype=torch.float32)
output = model(images)

output = output.mean(dim=1, keepdim=True)
output = output.view(16, 1, 512, 512)
output = output.detach().cpu().numpy()

gt_images = labels.numpy()
fig, axes = plt.subplots(nrows=2, ncols=10, sharex=True, sharey=True, figsize=(25,4))

# original images on top row, reconstructed on bottom
for images, row in zip([ output, gt_images], axes):
    for img, ax in zip(images, row):
        if torch.is_tensor(img):
            img = img.cpu().numpy()
        #img_squeezed = np.squeeze(img[0, :, :])

        # Transpose the image data to (height, width, channels)
        img_transposed = np.transpose(img, (1, 2, 0))

        if img_transposed.shape[2]>1:
            img_transposed=img_transposed[:,:,0]

        ax.imshow(img_transposed, cmap='gray')
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

plt.show()


# fig, axes = plt.subplots(nrows=3, ncols=10, sharex=True, sharey=True, figsize=(25,4))

# # original images on top row, reconstructed on bottom
# for images, row in zip([images, output, gt_images], axes):
#     for img, ax in zip(images, row):
#         if torch.is_tensor(img):
#             img = img.cpu().numpy()
#         img_squeezed = np.squeeze(img[0, :, :])
#         ax.imshow(img_squeezed, cmap='gray')
#         ax.get_xaxis().set_visible(False)
#         ax.get_yaxis().set_visible(False)

# plt.show()