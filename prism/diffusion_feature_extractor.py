from typing import Dict, List, Optional, Tuple, Union, Any
import PIL
import torch
from torchvision.transforms.functional import resize

from .pipeline_zero1to3 import Zero1to3StableDiffusionPipeline




class DiffusionFeatureExtractor:
    """
    Unified diffusion feature extractor for Zero123 view synthesis.
    
    Single class that combines:
    - Pipeline initialization and management
    - Low-level single-timestep feature extraction
    - High-level multi-timestep batch processing
    
    Handles all diffusion-based feature extraction without requiring
    separate SDFeaturizer or OneStepSDPipeline classes.
    
    Can be used at multiple abstraction levels:
    - Low-level: forward_single() for single timestep extraction
    - High-level: __call__() for batch processing across timesteps
    """

    ZERO123_DEFAULT_HEIGHT = 256
    ZERO123_DEFAULT_WIDTH = 256
    DEFAULT_SEED = 42
    
    def __init__(
        self,
        t_list: Optional[List[int]] = [0],
        device: str = 'cuda',
        model_path: Optional[str] = None,
    ):
        """
        Initialize the diffusion feature extractor.
        
        Args:
            t_list: List of diffusion timesteps to extract features at. If None, 
                   features must be extracted via forward_single() manually.
            device: Device to load model on ("cuda" or "cpu")
            model_path: Path to Zero123 model checkpoint
        """
        self.t_list = t_list or []
        self.device = device
        self.model_path = model_path
        self.hook_handles = []


        self.features_length = {
            'down_block_0': 320, 
            'down_block_1': 640, 
            'down_block_2': 1280, 
            'down_block_3': 1280, 
            'mid_block': 1280, 
            'up_block_0': 1280, 
            'up_block_1': 1280, 
            'up_block_2': 640, 
            'up_block_3': 320
            }
        self.total_features_length = sum(self.features_length.values())        
        # Initialize the Zero1to3 pipeline
        self._init_pipeline()

    def _init_pipeline(self):
        """Initialize the Zero123 diffusion pipeline."""
        self.pipeline = Zero1to3StableDiffusionPipeline.from_pretrained(
            self.model_path,
            torch_dtype=torch.float32
        )
        self._register_hooks()
            
        self.pipeline.scheduler.set_timesteps(50, device=self.device)
        self.pipeline.enable_vae_tiling()
        self.pipeline.to(self.device)

    def _register_hooks(self):
        """Register forward hooks on UNet layers to capture features."""
        self._hook_features = {}
        
        def create_hook(name):
            def hook(module, input, output):
                # Store spatially pooled features
                if isinstance(output, tuple):
                    output = output[0]
                self._hook_features[name] = output
            return hook
        
        # Register hooks on down blocks
        for i, block in enumerate(self.pipeline.unet.down_blocks):
            handle = block.register_forward_hook(create_hook(f'down_block_{i}'))
            self.hook_handles.append(handle)
        
        # Register hook on mid block
        handle = self.pipeline.unet.mid_block.register_forward_hook(create_hook('mid_block'))
        self.hook_handles.append(handle)
        
        # Register hooks on up blocks
        for i, block in enumerate(self.pipeline.unet.up_blocks):
            handle = block.register_forward_hook(create_hook(f'up_block_{i}'))
            self.hook_handles.append(handle)

    def _clear_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []
        self._hook_features = {}

    @torch.no_grad()
    def _extract_features(
        self,
        target_imgs: Union[torch.Tensor, PIL.Image.Image] = None,
        source_imgs: Union[torch.Tensor, PIL.Image.Image] = None,
        poses: Union[List[float], List[List[float]]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        t: int = 0,
        num_images_per_prompt: int = 1,
        guidance_scale: float = 1.0,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        clip_skip: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Internal method to extract raw UNet features at a specific timestep.
        
        Implements the core diffusion pipeline forward pass with feature gathering.
        """

        height = height or self.pipeline.unet.config.sample_size * self.pipeline.vae_scale_factor
        width = width or self.pipeline.unet.config.sample_size * self.pipeline.vae_scale_factor
        
        # Resize images to match specified height/width before processing
        source_imgs = resize(source_imgs, size=[height, width])
        target_imgs = resize(target_imgs, size=[height, width])
        
        callback_steps = None
        self.pipeline.check_inputs(target_imgs, height, width, callback_steps, latents)

        self.pipeline._guidance_scale = guidance_scale
        self.pipeline._guidance_rescale = guidance_rescale
        self.pipeline._clip_skip = clip_skip
        self.pipeline._cross_attention_kwargs = cross_attention_kwargs
        self.pipeline._interrupt = False

        if isinstance(target_imgs, PIL.Image.Image):
            batch_size = 1
        elif isinstance(target_imgs, list):
            batch_size = len(target_imgs)
        elif latents is None:
            batch_size = target_imgs.shape[0]
        else:
            batch_size = latents.shape[0]
        
        device = self.pipeline._execution_device

        prompt_embeds = self.pipeline._encode_image_with_pose(
            source_imgs, poses, device, num_images_per_prompt, self.pipeline.do_classifier_free_guidance
        )

        t = torch.tensor(t, dtype=torch.int64, device=device)

        noise = self.pipeline.prepare_latents(
            batch_size * num_images_per_prompt,
            4,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        if latents is None:
            orig_latents = self.pipeline.prepare_img_latents(
                target_imgs,
                batch_size * num_images_per_prompt,
                prompt_embeds.dtype,
                device,
                generator,
                False
            )
            orig_latents = self.pipeline.vae.config.scaling_factor * orig_latents
            latents = self.pipeline.scheduler.add_noise(orig_latents, noise, t)
        
        img_latents = self.pipeline.prepare_img_latents(
            source_imgs,
            batch_size * num_images_per_prompt,
            prompt_embeds.dtype,
            device,
            generator,
            self.pipeline.do_classifier_free_guidance
        )

        latent_model_input = torch.cat([latents] * 2) if self.pipeline.do_classifier_free_guidance else latents
        latent_model_input = self.pipeline.scheduler.scale_model_input(latent_model_input, t)
        latent_model_input = torch.cat([latent_model_input, img_latents], dim=1)

        # Trigger forward pass and collect features from hooks
        self._hook_features = {}
        _ = self.pipeline.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds)
        features_dict = self._hook_features
        
        return features_dict

    @torch.no_grad()
    def forward_single(
        self,
        target_imgs: Union[torch.Tensor, PIL.Image.Image] = None,
        source_imgs: Union[torch.Tensor, PIL.Image.Image] = None,
        poses: Union[List[float], List[List[float]]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        t: int = 0,
        ensemble_size: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract features at a single diffusion timestep (global mode).
        
        Args:
            target_imgs: Target view images
            source_imgs: Source view images
            poses: Camera poses [azimuth, elevation, distance] per sample
            height: Image height
            width: Image width
            t: Diffusion timestep to extract at
            ensemble_size: Number of ensemble samples
            
        Returns:
            Dict mapping layer names to feature tensors (global mean pooled)
        """
        features_dict = self._extract_features(
            target_imgs=target_imgs,
            source_imgs=source_imgs,
            poses=poses,
            height=height,
            width=width,
            t=t,
            num_images_per_prompt=ensemble_size,
            generator=torch.Generator().manual_seed(self.DEFAULT_SEED)
        )

        # Process features with global pooling (mean over spatial and ensemble dims)
        for layer, unet_output in features_dict.items():
            B_ensem, C, H, W = unet_output.shape
            unet_ft = unet_output.view(B_ensem // ensemble_size, ensemble_size, C, H, W)
            features_dict[layer] = unet_ft.mean(dim=(1, -2, -1))

        return features_dict

    def __call__(self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Extract features across all timesteps in t_list from a batch.
        
        Args:
            batch: Tuple of (source_images, target_images, azimuth_diffs)
            
        Returns:
            Dict[timestep -> Dict[layer -> features]]
        """            
        source_images, target_images, azimuth_diffs = batch
        # Normalize images from [0, 1] to [-1, 1]
        source_images, target_images = (img * 2 - 1 for img in [source_images, target_images])

        features_dict: Dict[int, Dict[str, torch.Tensor]] = {}
        for t in self.t_list:
            features_dict[t] = self.forward_single(
                target_imgs=target_images,
                source_imgs=source_images,
                poses=[[0, az.item() if isinstance(az, torch.Tensor) else az, 0] for az in azimuth_diffs],
                height=self.ZERO123_DEFAULT_HEIGHT,
                width=self.ZERO123_DEFAULT_WIDTH,
                t=t,
                ensemble_size=1,
            )

        return features_dict
