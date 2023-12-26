import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from keras.preprocessing.image import img_to_array, load_img
from keras.preprocessing.image import array_to_img
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

# class DenoisingAutoencoder(nn.Module):
#     def __init__(self):
#         super(DenoisingAutoencoder, self).__init__()
#         self.encoder = nn.Sequential(
#             nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(),
#         )
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose2d(
#                 128, 64, kernel_size=3, stride=2, padding=1, output_padding=1
#             ),
#             nn.ConvTranspose2d(
#                 64, 32, kernel_size=3, stride=2, padding=1, output_padding=1
#             ),
#             nn.ReLU(),
#             nn.ConvTranspose2d(
#                 32, 1, kernel_size=3, stride=2, padding=1, output_padding=1
#             ),
#             nn.Sigmoid(),
#         )

#     def forward(self, x):
#         x = self.encoder(x)
#         x = self.decoder(x)
#         return x

class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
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
        # Encoder
        x1 = F.relu(self.encoder[0](x))
        x2 = F.relu(self.encoder[2](x1))
        x3 = self.encoder[4](x2)

        # Decoder with skip connections
        x = self.decoder[0](x3) + x2
        x = F.relu(x)
        x = self.decoder[2](x) + x1
        x = F.relu(x)
        x = self.decoder[4](x)

        return x


# Function to load and preprocess images
def load_integral_images(integral_folder, img_height, img_width):
    integral_images = []
    #   filenames = []
    # Set the fixed prefix for blurred images
    blurred_prefix = "_integral_at_focal_plane_0"

    # Load blurred images
    os_listdir = os.listdir(integral_folder)
    os_listdir.sort(key=lambda x: [int(i) for i in x.split("_")[:2]])
    for filename in os_listdir:
        if filename.endswith(".png") and blurred_prefix in filename:
            # Load blurred image
            integral_image = load_img(
                os.path.join(integral_folder, filename),
                color_mode="grayscale",
                target_size=(img_height, img_width),
            )
            integral_image = img_to_array(integral_image)
            integral_image = torch.from_numpy(integral_image)
            integral_images.append(integral_image)
    #           filenames.append(filename)

    return torch.stack(integral_images)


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
    integral_folder = (
        "/home/eram/Workspaces/jku/computer_vision_project/content/integrals"
    )
    gt_folder = "/home/eram/Workspaces/jku/computer_vision_project/content/gt"
    results_folder = "/home/eram/Workspaces/jku/computer_vision_project/content/results"

    # Image dimensions
    img_height = 512
    img_width = 512

    # Load blurred and ground truth images
    integral_images = load_integral_images(integral_folder, img_height, img_width)

    # Blurred images need to permute with (0, 3, 1, 2) to adjust to the dimensions required by the auto-encoder - Don't know what this is, but it works!
    integral_images = integral_images.permute(0, 3, 1, 2)
    ground_truth_images = load_ground_truth_images(gt_folder, img_height, img_width)


    # Train-test split
    x_train, x_val, y_train, y_val = train_test_split(
        integral_images,
        ground_truth_images,
        test_size=0.2,
        shuffle=False,
        random_state=seed,
    )
     # Permute the dimensions of the target tensors
    y_train = y_train.permute(0, 3, 1, 2)
    y_val = y_val.permute(0, 3, 1, 2)

    # Define the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenoisingAutoencoder().to(device)

    # Define loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Convert the NumPy arrays to PyTorch tensors
    # x_train_tensor = torch.stack(x_train).float()
    # y_train_tensor = torch.stack(y_train).float()
    # x_val_tensor = torch.stack(x_val).float()
    # y_val_tensor = torch.stack(y_val).float()

    # Create PyTorch datasets
    train_dataset = TensorDataset(x_train, y_train)
    val_dataset = TensorDataset(x_val, y_val)

    # Create PyTorch data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=False,
        worker_init_fn=np.random.seed(seed),
    )  # set random seed for reproducibility
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        worker_init_fn=np.random.seed(seed),
    )
    model.eval()  # Set the model to evaluation mode

    # # Create separate lists for training and validation denoised images
    # predicted_images_train = []
    # predicted_images_val = []

    x_val_tensor = x_val.to(device)  # ensure x_val is on the correct device
    model.eval()  # set model to evaluation mode
    with torch.no_grad():  # disable gradient computation
        predicted_images = model(x_val_tensor)  # get model predictions

    # # Generate denoised images for training data
    # with torch.no_grad():
    #     for data, _ in train_loader:
    #         data = data.to(device)
    #         outputs = model(data)
    #         predicted_images_train.append(outputs.cpu())

    # # Generate denoised images for validation data
    # with torch.no_grad():
    #     for data, _ in val_loader:
    #         data = data.to(device)
    #         outputs = model(data)
    #         predicted_images_val.append(outputs.cpu())
    # Display results
    fig, axs = plt.subplots(
        3, 3, figsize=(15, 25)
    )  # Create a figure with 5 rows and 3 columns of subplots

    for i in range(3):  # Change the range if you want to display more or fewer images
        axs[i, 0].imshow(x_val[i].squeeze(), cmap="gray")
        axs[i, 0].set_title("Integral Image")

        axs[i, 1].imshow(y_val[i].squeeze(), cmap="gray")
        axs[i, 1].set_title("Ground Truth")

        axs[i, 2].imshow(predicted_images[i].squeeze(), cmap="gray")
        axs[i, 2].set_title("Predicted")

    plt.show()

# # Save denoised images from training set
# for batch_idx, batch in enumerate(denoised_images_train):
#     for img_idx, img in enumerate(batch):
#         img_array = img.cpu().detach().numpy()
#         img_array = img_array.squeeze()
#         img_array = np.expand_dims(img_array, axis=-1)
#         img = array_to_img(img_array)
#         # Extract the image number from the filename
#         image_number = filenames[batch_idx * len(batch) + img_idx].split('_')[0:2]
#         img.save(f"{results_folder}/denoised_train/{'_'.join(image_number)}_denoised_image_at_focal_plane_0.png")

# # Save denoised images from validation set
# for batch_idx, batch in enumerate(denoised_images_val):
#     for img_idx, img in enumerate(batch):
#         img_array = img.cpu().detach().numpy()
#         img_array = img_array.squeeze()
#         img_array = np.expand_dims(img_array, axis=-1)
#         img = array_to_img(img_array)
#         # Extract the image number from the filename
#         image_number = filenames[batch_idx * len(batch) + img_idx].split('_')[0:2]
#         img.save(f"{results_folder}/denoised_val/{'_'.join(image_number)}_denoised_image_at_focal_plane_0.png")

    # Train the model and get the predicted images
    predicted_images = fit(
        model, train_loader, val_loader, criterion, optimizer, device, num_epochs=20
    )

# for i in predicted_images:
#     img_array = i.cpu().detach().numpy()
#     img_array = img_array.squeeze()  # remove dimensions of size 1
#     img_array = np.expand_dims(img_array, axis=-1)  # add channel dimension
#     img = array_to_img(img_array)
#     img.save(f"{results_folder}/predicted_image_at_focal_plane_0.png", "png")
# To keep the plot open for 10 seconds
# plt.pause(10)

# To keep the plot open indefinitely
# while True:
#     plt.pause(1)


main()
