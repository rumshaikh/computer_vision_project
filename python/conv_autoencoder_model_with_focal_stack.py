import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import read_image
from torchvision.transforms import Grayscale, ToPILImage, ToTensor
from torchvision.utils import save_image

# Check if CUDA is available and set PyTorch to use GPU or CPU accordingly
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("CUDA is available! Training on GPU.")
else:
    device = torch.device("cpu")
    print("CUDA is not available. Training on CPU.")

def is_number(string_value):
   if string_value.startswith('-'):
       string_value = string_value[1:]
   try:
       float(string_value)
       return True
   except ValueError:
       return False

def parse_coordinates(file_path):
    x_output = 0
    y_output = 0
    # file_path = '/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/parameters/.txt'
    
    # Open the file and read the contents
    lines = []

    try:
        with open(os.path.join(file_path), 'r') as file:
            lines = file.readlines()
    except FileNotFoundError:
        print(f'Warning: File {file_path} not found. Skipping...')

    for line in lines:
        if line.startswith('person pose'):
            parts = line.split('=')[1].split()
            if is_number(parts[0]) and is_number(parts[1]):
                x, y = float(parts[0]), float(parts[1])
                # Assuming the coordinates are in the format "person pose (x,y,z,rot x, rot y, rot z) =  3 -1 0 0 0 0.0349066"
                # and you only need the x and y coordinates
                # Translate the coordinates from -10:10 to 0:20
                translated_x = x + 10
                translated_y = y + 10
                # Normalize the coordinates to 0:1
                normalized_x = translated_x / 20
                normalized_y = translated_y / 20
                # Scale to image size
                pixel_x = int(normalized_x * 511)
                pixel_y = int(normalized_y * 511)
                x_output = pixel_x
                y_output = pixel_y

    return x_output, y_output


def create_attention_mask(image_shape, person_coords, radius=10):
    mask = torch.zeros(image_shape)
    x, y = person_coords
    # Create a circular mask around the person's location
    for i in range(mask.shape[1]):
        for j in range(mask.shape[2]):
            if (i - x) ** 2 + (j - y) ** 2 <= radius ** 2:
                mask[:, i, j] = 1
    return mask

class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                256, 128, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(
                128, 64, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(
                64, 1, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, x1, x2, x3, attention_mask):
        # Stack the grayscale images along the channel dimension to create a 3-channel input
        x = torch.cat((x1, x2, x3), dim=1)
        # save_image(x, "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/x_torch.png")
        save_image(
            x,
            "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/x_before_attention.png",
        )

        # Apply the attention mask to the encoded features
        if attention_mask is not None:
            x = x * attention_mask

        save_image(
            x,
            "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/x_after_attention.png",
        )
        # Pass the stacked images through the encoder
        x = self.encoder(x)
        
        # Pass the encoded features through the decoder
        x = self.decoder(x)
        save_image(
            x,
            "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/x_final.png",
        )
        return x


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs):
    train_losses = []
    val_losses = []
    # best_val_loss = float("inf")
    # counter = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for (
            integral_image_0,
            integral_image_1,
            integral_image_2,
            targets,
            attention_mask,
        ) in train_loader:
            integral_image_0 = integral_image_0.to(device, dtype=torch.float32)
            integral_image_1 = integral_image_1.to(device, dtype=torch.float32)
            integral_image_2 = integral_image_2.to(device, dtype=torch.float32)
            targets = targets.to(device, dtype=torch.float32)
            attention_mask = attention_mask.to(device, dtype=torch.float32)
            optimizer.zero_grad()
            outputs = model(integral_image_0, integral_image_1, integral_image_2, attention_mask)
            # outputs = model(inputs)
            save_image(
                outputs,
                "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/outputs.png",
            )
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_losses.append(train_loss / len(train_loader))

        # Validation loss
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for (
                integral_image_0,
                integral_image_1,
                integral_image_2,
                targets,
                attention_mask
            ) in val_loader:
                integral_image_0, integral_image_1, integral_image_2 = (
                    integral_image_0.to(device, dtype=torch.float32),
                    integral_image_1.to(device, dtype=torch.float32),
                    integral_image_2.to(device, dtype=torch.float32),
                )
                targets = targets.to(device, dtype=torch.float32)
                attention_mask = attention_mask.to(device, dtype=torch.float32)
                outputs = model(integral_image_0, integral_image_1, integral_image_2, attention_mask)
                val_loss += criterion(outputs, targets).item()
        val_losses.append(val_loss / len(val_loader))

        # print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss:.4f}')

        # Early stopping
        # if val_loss < best_val_loss:
        #     best_val_loss = val_loss
        #     counter = 0
        # else:
        #     counter += 1
        # if counter >= patience:
        #     break

        print(
            f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}"
        )

    print("Training complete")
    model.eval()
    # torch.save(model.state_dict(), "model.pth")
    return model, train_losses, val_losses


def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    plt.imshow(inp, cmap="gray")
    if title is not None:
        plt.title(title)
    plt.pause(0.001)


# Hyperparameters
batch_size = 8
learning_rate = 1e-3


class IntegralImagesDataset(Dataset):
    def __init__(
        self,
        integrals_dir_0,
        integrals_dir_1,
        integrals_dir_2,
        gt_dir,
        parameters_dir,
        transform: transforms.Compose = None,
    ):
        self.integrals_dir_0 = integrals_dir_0
        self.integrals_dir_1 = integrals_dir_1
        self.integrals_dir_2 = integrals_dir_2
        self.gt_dir = gt_dir
        self.parameters_dir = parameters_dir
        self.transform = transform

        self.integrals_files_0 = sorted(os.listdir(integrals_dir_0))
        self.integrals_files_1 = sorted(os.listdir(integrals_dir_1))
        self.integrals_files_2 = sorted(os.listdir(integrals_dir_2))
        self.gt_files = sorted(os.listdir(gt_dir))
        self.parameters_files = sorted(os.listdir(parameters_dir))

    def __len__(self):
        return len(self.gt_files)

    def __getitem__(self, idx):
        # print('index number:',idx)
        integral_path_0 = os.path.join(
            self.integrals_dir_0, self.integrals_files_0[idx]
        )
        integral_path_1 = os.path.join(
            self.integrals_dir_1, self.integrals_files_1[idx]
        )
        integral_path_2 = os.path.join(
            self.integrals_dir_2, self.integrals_files_2[idx]
        )
        gt_path = os.path.join(self.gt_dir, self.gt_files[idx]
        )
        parameters_path = os.path.join(self.parameters_dir, self.parameters_files[idx])

        integral_image_0 = read_image(integral_path_0)
        integral_image_1 = read_image(integral_path_1)
        integral_image_2 = read_image(integral_path_2)
        gt_image = read_image(gt_path)

        to_pil_image = ToPILImage()
        to_grayscale = Grayscale(num_output_channels=1)
        to_tensor = ToTensor()

        integral_image_0 = self.transform(
            to_tensor(to_grayscale(to_pil_image(integral_image_0)))
        )
        integral_image_1 = self.transform(
            to_tensor(to_grayscale(to_pil_image(integral_image_1)))
        )
        integral_image_2 = self.transform(
            to_tensor(to_grayscale(to_pil_image(integral_image_2)))
        )
        gt_image = self.transform(to_tensor(to_grayscale(to_pil_image(gt_image))))
        
        # Get the coordinates from the text file
        person_coords = parse_coordinates(parameters_path)

        # Create the attention mask
        attention_mask = create_attention_mask(integral_image_0.shape, person_coords)

        return integral_image_0, integral_image_1, integral_image_2, gt_image, attention_mask


# Data loaders
train_dataset = IntegralImagesDataset(
    integrals_dir_0=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/integrals_plane_0",
    integrals_dir_1=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/integrals_plane_-0.9",
    integrals_dir_2=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/integrals_plane_-1.8",
    gt_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/gt/train",
    parameters_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/parameters",
    transform=transforms.Compose(
        [transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]
    ),
)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

# for testing purposes the same as the train dataset. Needs to be replaced by other directories after code runns.
val_dataset = IntegralImagesDataset(
    integrals_dir_0=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/val/integrals_plane_0",
    integrals_dir_1=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/val/integrals_plane_-0.9",
    integrals_dir_2=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/val/integrals_plane_-1.8",
    gt_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/gt/val",
    parameters_dir=r"/home/eram/Workspaces/jku/computer_vision_project/content_99/integrals/train/parameters",
    transform=transforms.Compose(
        [transforms.ToPILImage(), transforms.Grayscale(), transforms.ToTensor()]
    ),
)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# Model, criterion, and optimizer
model = ConvAutoencoder()
model = model.to(device)
criterion = nn.BCELoss()
# criterion = SSIMLoss().apply
# Define the weight decay
weight_decay = 0.001
# Instantiate the optimizer with the weight decay
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate, weight_decay=weight_decay
)
# RMSprop, SGD

# Train the model
num_epochs = 1
model, train_losses, val_losses = train_model(
    model, train_loader, val_loader, criterion, optimizer, num_epochs=num_epochs
)

# plt.figure(figsize=(12, 6))
# plt.plot(range(1, num_epochs + 1), train_losses, label="Train Loss")
# plt.plot(range(1, num_epochs + 1), val_losses, label="Val Loss")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()

# Visualize some results
dataiter = iter(val_loader)
integral_0, integral_1, integral_2, labels, attention_mask = next(dataiter)
integral_0 = integral_0.to(device, dtype=torch.float32)
integral_1 = integral_1.to(device, dtype=torch.float32)
integral_2 = integral_2.to(device, dtype=torch.float32)
attention_mask = attention_mask.to(device, dtype=torch.float32)
output = model(integral_0, integral_1, integral_2, attention_mask)

save_image(
    output,
    "/home/eram/Workspaces/jku/computer_vision_project/from-dataset/output.png",
)

output = output.mean(dim=1, keepdim=True)
output = output.view(8, 1, 512, 512)
output = output.detach().cpu().numpy()

gt_images = labels.numpy()
fig, axes = plt.subplots(nrows=2, ncols=10, sharex=True, sharey=True, figsize=(25, 4))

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
