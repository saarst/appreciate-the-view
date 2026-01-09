import os
from typing import Dict, List, Optional, Any, Union
import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file
import torch.nn.functional as F
from .diffusion_feature_extractor import DiffusionFeatureExtractor
from huggingface_hub import snapshot_download



class DimensionReduce(nn.Module):
    """
    Produces compact normalized embeddings from multi-timestep features.
    """
    def __init__(self, dim: int):
        """
        - dim (int): Feature vector dimension per element
        - device (str): Device to place tensors on (default: "cuda")
        """
        super().__init__()

        self.dim = dim

        self.layers = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Dropout(p=0.1),
            nn.SiLU(),
            nn.Linear(dim // 2, dim // 4),
            nn.Dropout(p=0.1),
        )

    def forward(self, x: torch.Tensor):
        x_normalized = F.normalize(x, p=2, dim=-1)
        x_reduced = self.layers(x_normalized)
        x_reduced_normalized = F.normalize(x_reduced, p=2, dim=1)
        return x_reduced_normalized

    def save_weights(self, path: str):
        """Save model weights to a file (safetensors or torch format)."""
        save_file(self.state_dict(), path)


    def load_weights(self, path: str, device: Union[str, torch.device] = 'cpu'):
        """
        Load model weights from a file.
        
        Args:
            path: Path to weights file (safetensors or torch)
            device: Device to load weights to
            
        """
        checkpoint = load_file(path, device=str(device))
        self.load_state_dict(checkpoint, strict=True)
        

    @property
    def device(self) -> torch.device:
        """Returns the actual device of the model parameters."""
        return next(self.parameters()).device


def _resolve_model_path(backbone_path: str) -> str:
    """
    Resolve model path - supports both local paths and HuggingFace Hub repo IDs.
    
    Args:
        backbone_path: Either a local directory path or HuggingFace Hub repo ID
                      (e.g., 'saarst/prism-models')
    
    Returns:
        Path to model directory
    """
    # If path exists locally, use it
    if os.path.exists(backbone_path):
        return backbone_path
    
    # Otherwise, treat as HuggingFace Hub repo ID and download
    print(f"Downloading models from {backbone_path}...")
    model_path = snapshot_download(backbone_path, repo_type="model")
    print(f"Models downloaded to: {model_path}")
    return model_path


class PRISMEmbedder(nn.Module):
    """
    Pipeline embedder that chains DiffusionFeatureExtractor (unified feature extraction)
    with TemporalAggregator (lightweight num_timesteps-element aggregator) to produce a
    compact, normalized embedding.
    Attributes:
    - t_list is the list of diffusion timesteps to extract features from
    """

    def __init__(
        self,
        t_list: List[int] = [0],
        device: str = 'cuda',
        repo_id: str = 'saar-st/prism-models',
        backbone_path: Optional[str] = None,
        dim_reducer_path: Optional[str] = None,
    ):
        """
        Initialize PRISMEmbedder with automatic model downloading from HuggingFace Hub.
        
        Args:
            t_list: List of diffusion timesteps
            device: Device to use ('cuda' or 'cpu')
            repo_id: HuggingFace Hub repo ID for the model (default: 'saar-st/prism-models').
                    Used as fallback if backbone_path or dim_reducer_path are not provided.
            backbone_path: Optional local path to backbone model directory. If None,
                          downloads from repo_id.
            dim_reducer_path: Optional local path to DimensionReduce weights. If None,
                         downloads from repo_id.
        """
        super().__init__()
        self.t_list = t_list
        self.num_timesteps = len(t_list)
        
        # Resolve repo path once if needed for defaults
        repo_path = None
        if backbone_path is None or dim_reducer_path is None:
            repo_path = _resolve_model_path(repo_id)
        
        # Use provided backbone_path or construct from repo_id
        if backbone_path is None:
            backbone_path = os.path.join(repo_path, 'zero1to3-xl')
        
        self.backbone = DiffusionFeatureExtractor(
            t_list=t_list,
            device=device,
            model_path=backbone_path,
        )
        
        if dim_reducer_path is None:
            dim_reducer_path = os.path.join(repo_path, 'dim_reducer.safetensors')

        self.dim_reducer = DimensionReduce(
            dim=self.backbone.total_features_length, 
            )
        
        self.dim_reducer.load_weights(dim_reducer_path, device=device)
        self.dim_reducer.eval()
        self.to(device)

    @torch.no_grad()
    def forward(self, batch):
        """
        batch: (source_images, target_images, azimuth_diffs)
        Returns: embeddings or (embeddings, weights) in eval mode
        """
        feats: Dict[Any, Dict[str, torch.Tensor]] = self.backbone(batch)
        t_feats = feats[self.t_list[0]]
        t_feats_block_list = [t_feats[block] for block in self.backbone.features_length.keys()]  # each B x C
        t_feats_tensor = torch.cat(t_feats_block_list, dim=1)
        embeddings = self.dim_reducer(t_feats_tensor)
        return embeddings