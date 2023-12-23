import torch
from torch import nn
import os
import numpy as np
import re
from keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# Set seed for PyTorch and NumPy
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

# Set the paths to your blurred and ground truth folders
blurred_folder = '/content/blured'

gt_folder = '/content/gt'

results_folder = '/content/res'

# Image dimensions
img_height = 256
img_width = 256

# Function to load and preprocess images


def load_blurred_images(blurred_folder, img_height, img_width):
    blurred_images = []

    # Set the fixed prefix for blurred images
    blurred_prefix = "_integral_at_focal_plane_0"

    # Load blurred images
    for filename in os.listdir(blurred_folder):
        if filename.endswith(".png") and blurred_prefix in filename:
            # Extract the suffix with a regex pattern
            suffix = re.search(r'\d+_\d+', filename).group()

            # Load blurred image
            blurred_image = load_img(os.path.join(blurred_folder, filename), color_mode='grayscale', target_size=(img_height, img_width))
            blurred_image = img_to_array(blurred_image) / 255.0

            blurred_images.append((suffix, blurred_image))

    # Sort blurred images based on the extracted suffix
    blurred_images.sort(key=lambda x: int(x[0].split('_')[1]))

    # Extract only the images without the suffix for the return value
    return np.array([item[1] for item in blurred_images])

def load_ground_truth_images(gt_folder, img_height, img_width):
    ground_truth_images = []

    # Set the fixed prefix for ground truth images
    gt_prefix = "GT_pose_0_thermal.png"

    # Load ground truth images
    for filename in os.listdir(gt_folder):
        if filename.endswith(".png") and gt_prefix in filename:
            # Extract the suffix with a regex pattern
            suffix = re.search(r'\d+_\d+', filename).group()

            # Load ground truth image
            ground_truth_image = load_img(os.path.join(gt_folder, filename), color_mode='grayscale', target_size=(img_height, img_width))
            ground_truth_image = img_to_array(ground_truth_image) / 255.0

            ground_truth_images.append((suffix, ground_truth_image))

    # Sort ground truth images based on the extracted suffix
    ground_truth_images.sort(key=lambda x: int(x[0].split('_')[1]))

    # Extract only the images without the suffix for the return value
    return np.array([item[1] for item in ground_truth_images])

# Load blurred and ground truth images
blurred_images = load_blurred_images(blurred_folder, img_height, img_width)
ground_truth_images = load_ground_truth_images(gt_folder, img_height, img_width)

# Train-test split
x_train, x_val, y_train, y_val = train_test_split(blurred_images, ground_truth_images, test_size=0.2, random_state=42)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, use_act=True, **kwargs):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, padding_mode="reflect", **kwargs)
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, **kwargs),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True) if use_act else nn.Identity()
        )

    def forward(self, x):
        return self.conv(x)

class RestorationAutoencoder(nn.Module):
    def __init__(self, in_channels=1, features=[64, 128, 256]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        for feature in features:
            self.downs.append(
                ConvBlock(in_channels, feature, kernel_size=3, stride=2, padding=1)
            )
            in_channels = feature

        for feature in reversed(features):
            self.ups.append(
                ConvBlock(feature*2, feature, down=False, kernel_size=3, stride=2, padding=1, output_padding=1)
            )

        self.bottleneck = ConvBlock(features[-1], features[-1]*2, kernel_size=3, stride=2, padding=1)
        self.final_up = ConvBlock(features[0]*2, 1, down=False, use_act=False, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx, up in enumerate(self.ups):
            x = up(torch.cat([x, skip_connections[idx]], 1))

        return self.final_up(torch.cat([x, skip_connections[-1]], 1))
    

# Define the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RestorationAutoencoder().to(device)

# Define loss function and optimizer
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Convert the NumPy arrays to PyTorch tensors
x_train_tensor = torch.tensor(x_train).float()
y_train_tensor = torch.tensor(y_train).float()
x_val_tensor = torch.tensor(x_val).float()
y_val_tensor = torch.tensor(y_val).float()

# Create PyTorch datasets
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
val_dataset = TensorDataset(x_val_tensor, y_val_tensor)

# Create PyTorch data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, worker_init_fn=np.random.seed(seed)) # set random seed for reproducibility
val_loader = DataLoader(val_dataset, batch_size=32, worker_init_fn=np.random.seed(seed))

# Training loop
predicted_images = []
def fit(model, train_loader, val_loader, criterion, optimizer, num_epochs=3, device=device):
    model.to(device)
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if batch_idx % 100 == 99:
                print(f"Epoch [{epoch + 1}/{num_epochs}] "
                      f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                      f"Loss: {running_loss / 100:.4f}")
                running_loss = 0.0
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                predicted_images.append(outputs)
                val_loss += criterion(outputs, target).item()
            val_loss /= len(val_loader)
            print(f"Validation Loss: {val_loss:.4f}")

# Train the model
fit(model, train_loader, val_loader, criterion, optimizer, num_epochs=3)

# Display results
for i in range(5):  # Change the range if you want to display more or fewer images
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(x_val[i, :, :, 0], cmap='gray')
    plt.title('Blurred Image')

    plt.subplot(1, 3, 2)
    plt.imshow(y_val[i, :, :, 0], cmap='gray')
    plt.title('Ground Truth')

    plt.subplot(1, 3, 3)
    plt.imshow(predicted_images[i, :, :, 0], cmap='gray')
    plt.title('Predicted')

    plt.show()
