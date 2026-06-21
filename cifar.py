import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================
# TASK GROUP 1: Setup and Loading
# ============================================

# Task 1: CIFAR-10 class names in exact order
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
print(f"Task 1: Class names = {class_names}")

# Task 2: Load CIFAR-10 testing set with tensor preprocessing
transform = transforms.ToTensor()

test_dataset = torchvision.datasets.CIFAR10(
    root="/home/ccuser/data",
    train=False,
    download=True,
    transform=transform
)
print(f"Task 2: Loaded {len(test_dataset)} test images")

# Task 3: Create subset of first 100 test images using Subset()
test_subset = Subset(test_dataset, list(range(100)))
test_loader = DataLoader(test_subset, batch_size=8, shuffle=False)
print(f"Task 3: Created subset with {len(test_subset)} images, DataLoader batch_size=8")

# Task 4: Load pretrained CLIP from Hugging Face
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_model = clip_model.to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print(f"Task 4: Loaded CLIP model and processor, moved to {device}")

# ============================================
# TASK GROUP 2: Building and Training Autoencoder
# ============================================

# Task 5: Create convolution-based autoencoder class CIFARAutoencoder
class CIFARAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: compresses 32x32x3 image to latent representation
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),  # 32x32 -> 16x16
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 8x8 -> 4x4
            nn.ReLU()
        )
        # Decoder: reconstructs from latent representation to 32x32x3
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),  # 16x16 -> 32x32
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

print("Task 5: Defined CIFARAutoencoder class")

# Task 6: Create instance and move to device
autoencoder = CIFARAutoencoder()
autoencoder = autoencoder.to(device)
print(f"Task 6: Created autoencoder instance, moved to {device}")

# Task 7: Load pretrained autoencoder weights
state_dict = torch.load("cifar_autoencoder.pt", map_location=device, weights_only=True)
autoencoder.load_state_dict(state_dict)
print("Task 7: Loaded pretrained weights from cifar_autoencoder.pt")

# Task 8: Set autoencoder to evaluation mode
autoencoder.eval()
print("Task 8: Set autoencoder to evaluation mode")

# Task 9: Pass 100 test images through autoencoder
reconstructed_images_list = []
true_labels_list = []
original_images_list = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = autoencoder(images)
        
        reconstructed_images_list.append(outputs.cpu())
        true_labels_list.extend(labels.tolist())
        original_images_list.append(images.cpu())

print(f"Task 9: Generated reconstructed images for {len(true_labels_list)} images")

# Task 10: Concatenate all reconstructed batches
reconstructed_images = torch.cat(reconstructed_images_list, dim=0)
original_images = torch.cat(original_images_list, dim=0)
print(f"Task 10: Concatenated reconstructed images shape: {reconstructed_images.shape}")

# ============================================
# TASK GROUP 3: CLIP Zero-Shot Classification
# ============================================

# Task 11: Generate text descriptions for zero-shot labels
text_descriptions = [f"a photo of a {name}" for name in class_names]
print(f"Task 11: Text descriptions = {text_descriptions[:3]}...")

# Task 12: Create zero_shot_classification function
def tensor_to_pil(image_tensor):
    """Convert PyTorch tensor to PIL Image"""
    image_tensor = image_tensor.detach().cpu().clamp(0, 1)
    if image_tensor.ndim == 3:
        return transforms.ToPILImage()(image_tensor)
    return transforms.ToPILImage()(image_tensor[0])

def zero_shot_classification(image_tensor, texts, model, processor, device):
    """
    Perform zero-shot classification with CLIP.
    Converts tensor to PIL, processes with CLIP, returns similarity scores and probabilities.
    """
    pil_image = tensor_to_pil(image_tensor)
    
    inputs = processor(text=texts, images=pil_image, return_tensors="pt", padding=True).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits_per_image
        probs = logits.softmax(dim=1).squeeze(0)
    
    return logits.squeeze(0).cpu(), probs.cpu()

print("Task 12: Created zero_shot_classification function")

# Task 13: Predict labels for reconstructed images
reconstructed_preds = []
reconstructed_probs_list = []

for img in reconstructed_images:
    logits, probs = zero_shot_classification(img, text_descriptions, clip_model, clip_processor, device)
    reconstructed_probs_list.append(probs.numpy())
    predicted_class_idx = int(torch.argmax(probs))
    reconstructed_preds.append(class_names[predicted_class_idx])

print(f"Task 13: Predicted {len(reconstructed_preds)} reconstructed image labels")

# Task 14: Predict labels for original images
original_preds = []
original_probs_list = []

for img in original_images:
    logits, probs = zero_shot_classification(img, text_descriptions, clip_model, clip_processor, device)
    original_probs_list.append(probs.numpy())
    predicted_class_idx = int(torch.argmax(probs))
    original_preds.append(class_names[predicted_class_idx])

print(f"Task 14: Predicted {len(original_preds)} original image labels")

# ============================================
# TASK GROUP 4: Comparing Performance
# ============================================

# Task 15: Compute overall accuracy
accuracy_reconstructed = accuracy_score(true_labels_list, [class_names.index(p) for p in reconstructed_preds])
accuracy_original = accuracy_score(true_labels_list, [class_names.index(p) for p in original_preds])

print(f"\nTask 15: Overall Accuracy")
print(f"  Reconstructed: {accuracy_reconstructed:.4f} ({accuracy_reconstructed*100:.2f}%)")
print(f"  Original:      {accuracy_original:.4f} ({accuracy_original*100:.2f}%)")
print(f"  Difference:    {accuracy_original - accuracy_reconstructed:.4f}")

# Task 16: Create classification reports
report_reconstructed = classification_report(
    true_labels_list,
    [class_names.index(p) for p in reconstructed_preds],
    target_names=class_names
)
report_original = classification_report(
    true_labels_list,
    [class_names.index(p) for p in original_preds],
    target_names=class_names
)

print(f"\nTask 16: Classification Reports")
print("\n--- Reconstructed Images ---")
print(report_reconstructed)
print("\n--- Original Images ---")
print(report_original)

# Task 17: Visualize as heatmaps
report_reconstructed_dict = classification_report(
    true_labels_list,
    [class_names.index(p) for p in reconstructed_preds],
    target_names=class_names,
    output_dict=True
)
report_original_dict = classification_report(
    true_labels_list,
    [class_names.index(p) for p in original_preds],
    target_names=class_names,
    output_dict=True
)

df_reconstructed = pd.DataFrame(report_reconstructed_dict).T
df_original = pd.DataFrame(report_original_dict).T

df_reconstructed = df_reconstructed.loc[class_names, ["precision", "recall", "f1-score"]]
df_original = df_original.loc[class_names, ["precision", "recall", "f1-score"]]

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
sns.heatmap(df_reconstructed, annot=True, cmap="Blues", vmin=0, vmax=1, ax=axes[0], fmt=".3f")
axes[0].set_title("Reconstructed Images", fontsize=14)
axes[0].set_ylabel("Class")
axes[0].set_xlabel("Metric")
sns.heatmap(df_original, annot=True, cmap="Greens", vmin=0, vmax=1, ax=axes[1], fmt=".3f")
axes[1].set_title("Original Images", fontsize=14)
axes[1].set_ylabel("Class")
axes[1].set_xlabel("Metric")
plt.tight_layout()
plt.show()

# Task 18: DataFrame showing difference in metrics
diff_df = df_original - df_reconstructed
print(f"\nTask 18: Difference (Original - Reconstructed)")
print(diff_df)

# Task 19: Side-by-side visualization of first 10 images
fig, axes = plt.subplots(2, 10, figsize=(20, 4))
for i in range(10):
    orig_img = original_images[i].permute(1, 2, 0).numpy()
    recon_img = reconstructed_images[i].permute(1, 2, 0).numpy()
    true_label = class_names[true_labels_list[i]]
    
    axes[0, i].imshow(orig_img)
    axes[0, i].axis("off")
    axes[0, i].set_title(f"Original\n{true_label}", fontsize=10)
    
    axes[1, i].imshow(recon_img)
    axes[1, i].axis("off")
    axes[1, i].set_title(f"Reconstructed\n{true_label}", fontsize=10)

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("ALL 19 TASKS COMPLETE!")
print("="*60)
