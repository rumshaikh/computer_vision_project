import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from keras.preprocessing.image import img_to_array, load_img
from keras.preprocessing.image import array_to_img
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 32, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 1, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


# Function to load and preprocess images
def load_blurred_images(blurred_folder, img_height, img_width):
    blurred_images = []

    # Set the fixed prefix for blurred images
    blurred_prefix = "_integral_at_focal_plane_0"

    # Load blurred images
    os_listdir = os.listdir(blurred_folder)
    os_listdir.sort(key=lambda x: [int(i) for i in x.split("_")[:2]])
    for filename in os_listdir:
        if filename.endswith(".png") and blurred_prefix in filename:
            # Load blurred image
            blurred_image = load_img(
                os.path.join(blurred_folder, filename),
                color_mode="grayscale",
                target_size=(img_height, img_width),
            )
            blurred_image = img_to_array(blurred_image)
            blurred_image = torch.from_numpy(blurred_image)
            blurred_images.append(blurred_image)

    return torch.stack(blurred_images)


def load_ground_truth_images(gt_folder, img_height, img_width):
    ground_truth_images = []

    # Set the fixed prefix for ground truth images
    gt_prefix = "GT_pose_0_thermal.png"

    # Load ground truth images
    os_listdir = os.listdir(gt_folder)
    os_listdir.sort(key=lambda x: [int(i) for i in x.split("_")[:2]])
    for filename in os_listdir:
        if filename.endswith(".png") and gt_prefix in filename:
            # Load ground truth image
            ground_truth_image = load_img(
                os.path.join(gt_folder, filename),
                color_mode="grayscale",
                target_size=(img_height, img_width),
            )
            ground_truth_image = img_to_array(ground_truth_image)
            ground_truth_image = torch.from_numpy(ground_truth_image)
            ground_truth_images.append(ground_truth_image)

    return torch.stack(ground_truth_images)


def fit(model, train_loader, val_loader, criterion, optimizer, device, num_epochs=3):
    predicted_images = []

    model.to(device)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            outputs = model(data)
            loss = criterion(outputs, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 100 == 99:
                print(
                    f"Epoch [{epoch + 1}/{num_epochs}] "
                    f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                    f"Loss: {running_loss / 100:.4f}"
                )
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

        return predicted_images


def main():
    # Set seed for PyTorch and NumPy
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Set the paths to your blurred and ground truth folders
    blurred_folder = (
        "/home/eram/Workspaces/jku/computer_vision_project/content/integrals"
    )
    gt_folder = "/home/eram/Workspaces/jku/computer_vision_project/content/gt"
    results_folder = "/home/eram/Workspaces/jku/computer_vision_project/content/results"

    # Image dimensions
    img_height = 256
    img_width = 256

    # Load blurred and ground truth images
    blurred_images = load_blurred_images(blurred_folder, img_height, img_width)

    # Blurred images need to permute with (0, 3, 1, 2) to adjust to the dimensions required by the auto-encoder - Don't know what this is, but it works!
    blurred_images = blurred_images.permute(0, 3, 1, 2)
    ground_truth_images = load_ground_truth_images(gt_folder, img_height, img_width)

    # Train-test split
    x_train, x_val, y_train, y_val = train_test_split(
        blurred_images, ground_truth_images, test_size=0.2, random_state=42
    )

    # Define the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenoisingAutoencoder().to(device)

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
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, worker_init_fn=np.random.seed(seed)
    )  # set random seed for reproducibility
    val_loader = DataLoader(
        val_dataset, batch_size=32, worker_init_fn=np.random.seed(seed)
    )

    # Train the model and get the predicted images
    predicted_images = fit(
        model, train_loader, val_loader, criterion, optimizer, device, num_epochs=3
    )
    # Convert the first predicted image to a PIL image and save it
    # Convert the first predicted image to a PIL image and save it
    for i in predicted_images:
        img_array = i.cpu().detach().numpy()
        img_array = img_array.squeeze()  # remove dimensions of size 1
        img_array = np.expand_dims(img_array, axis=-1)  # add channel dimension
        img = array_to_img(img_array)
        img.save(f"{}_integral_at_focal_plane_0.png"),
        
    # Display results
    # for i in range(5):  # Change the range if you want to display more or fewer images
    # plt.figure(figsize=(15, 5))

    # plt.subplot(1, 3, 1)
    # # plt.imshow(x_val[i, :, :, 0], cmap="gray")
    # plt.imshow(x_val[0].squeeze(), cmap="gray")
    # plt.title("Blurred Image")

    # plt.subplot(1, 3, 2)
    # # plt.imshow(y_val[i, :, :, 0], cmap="gray")
    # plt.imshow(y_val[0].squeeze(), cmap="gray")
    # plt.title("Ground Truth")

    # plt.subplot(1, 3, 3)
    # # plt.imshow(predicted_images[i, :, :, 0], cmap="gray")
    # plt.imshow(predicted_images[0].squeeze(), cmap="gray")
    # plt.title("Predicted")

    # plt.show()
    
    # # To keep the plot open for 10 seconds
    # # plt.pause(10)

    # # To keep the plot open indefinitely
    # while True:
    #     plt.pause(1)


main()
