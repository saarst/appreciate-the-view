import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from prism import PRISMEmbedder, compute_mmd

BATCH_SIZE = 32  # MMD requires larger batch sizes to be accurate
device = 'cuda'

def load_image_as_tensor(image_path: str, device: str = "cuda") -> torch.Tensor:
    """Load an image from disk and convert to a normalized tensor in [0, 1]."""
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.ToTensor(),  # Converts to [0, 1] and (C, H, W)
    ])
    return transform(img).unsqueeze(0).to(device)  # Add batch dimension

def make_random_batch(batch_size: int, H: int = 256, W: int = 256, device: str = "cuda",
                      az_range_deg: float = 180.0):
    """Generate a batch of random images with random azimuth differences."""
    source_images = torch.rand(batch_size, 3, H, W, device=device)
    target_images = torch.rand(batch_size, 3, H, W, device=device)
    azimuth_diffs = (torch.empty(batch_size, device="cpu")
                     .uniform_(-az_range_deg, az_range_deg)
                     .tolist())
    return (source_images, target_images, azimuth_diffs)

if __name__ == "__main__":
    prism_embedder = PRISMEmbedder()

    # Example 1: Load real images - source and target views
    examples_dir = os.path.dirname(__file__)
    source_image_path = os.path.join(examples_dir, "squirrel.png")
    target_image_path = os.path.join(examples_dir, "squirrel_67_5.png")
    
    print(f"Loading source image: {source_image_path}")
    print(f"Loading target image: {target_image_path}")
    
    source_image = load_image_as_tensor(source_image_path, device=device)
    target_image = load_image_as_tensor(target_image_path, device=device)
    print(f"Source image shape: {source_image.shape}")
    print(f"Target image shape: {target_image.shape}")
    
    # Create batch by replicating the source-target pair with known azimuth difference
    azimuth_diff = -67.5  # degrees between the two views
    source_images = source_image.repeat(BATCH_SIZE, 1, 1, 1)
    target_images = target_image.repeat(BATCH_SIZE, 1, 1, 1)
    azimuth_diffs = [azimuth_diff] * BATCH_SIZE
    
    batch_real = (source_images, target_images, azimuth_diffs)
    emb_real = prism_embedder(batch_real)
    print(f"Real image pair embeddings shape: {emb_real.shape}")
    
    # Example 2: Create a random batch for comparison
    batch_random = make_random_batch(batch_size=BATCH_SIZE, device=device, az_range_deg=180.0)
    emb_random = prism_embedder(batch_random)
    
    # Compute MMD between real image batch and random batch
    mmd_val = compute_mmd(emb_real, emb_random)
    print(f"\nMMD(real_image_pair_batch, random_batch) = {mmd_val.item():.4f}")
    print("(Higher MMD indicates more dissimilarity between distributions)")
    
    # L2 distance between embeddings (mean over batch)
    l2_dist = torch.norm(emb_real - emb_random, p=2, dim=1).mean()
    print(f"L2 mean distance (real vs random) = {l2_dist.item():.4f}")

    


