import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. DEVICE
# --------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)


# --------------------------------------------------
# 2. DATASET
# --------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=128,
    shuffle=True
)


# --------------------------------------------------
# 3. DIFFUSION PARAMETERS
# --------------------------------------------------

T = 1000

beta = torch.linspace(
    0.0001,
    0.02,
    T,
    device=device
)

alpha = 1.0 - beta

alpha_bar = torch.cumprod(alpha, dim=0)


# --------------------------------------------------
# 4. ADD NOISE
# --------------------------------------------------

def add_noise(images, timesteps):

    noise = torch.randn_like(images)

    sqrt_alpha_bar = torch.sqrt(
        alpha_bar[timesteps]
    )

    sqrt_one_minus_alpha_bar = torch.sqrt(
        1 - alpha_bar[timesteps]
    )

    sqrt_alpha_bar = sqrt_alpha_bar[:, None, None, None]
    sqrt_one_minus_alpha_bar = (
        sqrt_one_minus_alpha_bar[:, None, None, None]
    )

    noisy_images = (
        sqrt_alpha_bar * images
        +
        sqrt_one_minus_alpha_bar * noise
    )

    return noisy_images, noise


# --------------------------------------------------
# 5. SIMPLE CNN
# --------------------------------------------------

class DiffusionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                64, 32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                32, 1,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        return self.network(x)


model = DiffusionModel().to(device)


# --------------------------------------------------
# 6. OPTIMIZER
# --------------------------------------------------

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3
)


# --------------------------------------------------
# 7. TRAINING
# --------------------------------------------------

epochs = 5

for epoch in range(epochs):

    for images, _ in loader:

        images = images.to(device)

        batch_size = images.shape[0]

        # Random timestep
        timesteps = torch.randint(
            0,
            T,
            (batch_size,),
            device=device
        )

        # Add noise
        noisy_images, noise = add_noise(
            images,
            timesteps
        )

        # Predict the noise
        predicted_noise = model(noisy_images)

        # Compare predicted noise with actual noise
        loss = nn.functional.mse_loss(
            predicted_noise,
            noise
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    print(
        f"Epoch {epoch + 1}/{epochs} "
        f"Loss: {loss.item():.4f}"
    )


# --------------------------------------------------
# 8. GENERATE IMAGE
# --------------------------------------------------

@torch.no_grad()
def generate():

    model.eval()

    # Start with pure random noise
    image = torch.randn(
        1,
        1,
        28,
        28,
        device=device
    )

    for t in reversed(range(T)):

        predicted_noise = model(image)

        alpha_t = alpha[t]
        alpha_bar_t = alpha_bar[t]
        beta_t = beta[t]

        image = (
            1 / torch.sqrt(alpha_t)
        ) * (
            image
            -
            (
                beta_t /
                torch.sqrt(1 - alpha_bar_t)
            )
            * predicted_noise
        )

        # Add randomness except at final step
        if t > 0:

            noise = torch.randn_like(image)

            image += torch.sqrt(beta_t) * noise

    return image


# --------------------------------------------------
# 9. DISPLAY RESULT
# --------------------------------------------------

generated = generate()

generated = generated.squeeze().cpu()

plt.imshow(
    generated,
    cmap="gray"
)

plt.axis("off")
plt.savefig("generated_digit.png")
print("Saved generated image as generated_digit.png")