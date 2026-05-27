import logging

import PIL
import torch
from torchvision.transforms import ToPILImage, ToTensor
from typing import Optional
import numpy as np

from synclight.models.lbm import LBMModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ASPECT_RATIOS = {
    str(512 / 2048): (512, 2048),
    str(1024 / 1024): (1024, 1024),
    str(2048 / 512): (2048, 512),
    str(896 / 1152): (896, 1152),
    str(1152 / 896): (1152, 896),
    str(512 / 1920): (512, 1920),
    str(640 / 1536): (640, 1536),
    str(768 / 1280): (768, 1280),
    str(1280 / 768): (1280, 768),
    str(1536 / 640): (1536, 640),
    str(1920 / 512): (1920, 512),
}


@torch.no_grad()
def evaluate(
    model: LBMModel,
    source_images: list[PIL.Image.Image],
    lightmap_image: np.ndarray,
    num_sampling_steps: int = 1,
):
    """
    Evaluate the model on an image coming from the source distribution and generate a new image from the target distribution.

    Args:
        model (LBMModel): The model to evaluate.
        source_image (PIL.Image.Image): The source image to evaluate the model on.
        num_sampling_steps (int): The number of sampling steps to use for the model.

    Returns:
        PIL.Image.Image: The generated image.
    """

    ori_h_bg, ori_w_bg = source_images[0].size
    ar_bg = ori_h_bg / ori_w_bg
    closest_ar_bg = min(ASPECT_RATIOS, key=lambda x: abs(float(x) - ar_bg))
    source_dimensions = ASPECT_RATIOS[closest_ar_bg]

    for i in range(len(source_images)):
        source_images[i] = source_images[i].resize(source_dimensions)

    # Handle lightmap resizing based on input type
    if isinstance(lightmap_image, np.ndarray):
        # Convert to tensor and resize
        lightmap_tensor = torch.from_numpy(lightmap_image).permute(2, 0, 1).float()
        
        # Ensure shape is (B, C, H, W)
        if lightmap_tensor.dim() == 3:
            lightmap_tensor = lightmap_tensor.unsqueeze(0)  # Add batch dim
        
        # Resize: source_dimensions is (W, H) in PIL format
        lightmap = torch.nn.functional.interpolate(
            lightmap_tensor,
            size=(source_dimensions[1], source_dimensions[0]),
            mode="bilinear",
            align_corners=False,
        )
    else:
        # PIL Image
        lightmap = lightmap_image.resize(source_dimensions)
        lightmap = ToTensor()(lightmap).unsqueeze(0)

    batch = {}
    for idx, src_img in enumerate(source_images):
        batch[f"input{idx+1}"] = (ToTensor()(src_img).unsqueeze(0) * 2 - 1).cuda().to(torch.bfloat16)

    batch["lightmap1"] = lightmap.cuda().to(torch.bfloat16)
    model.conditioner.conditioners[0].config.image_keys = ['lightmap1' for _ in range(len(source_images))]

    model.source_key = [f"input{i+1}" for i in range(len(source_images))]
    model.conditioner
    z_source = []
    for key in model.source_key:
        z_source.append(model.vae.encode(batch[key]))

    z_source = torch.cat(z_source, dim=0)

    output_image = model.sample(
        z=z_source,
        num_steps=num_sampling_steps,
        conditioner_inputs=batch,
        max_samples=1,
    ).clamp(-1, 1)

    output_images = []
    #Iterate on batch dimension 
    for i in range(output_image.shape[0]):
        output_image_i = (output_image[i].float().cpu() + 1) / 2
        output_image_i = ToPILImage()(output_image_i)
        output_image_i = output_image_i.resize((ori_h_bg, ori_w_bg))
        output_images.append(output_image_i)
                    
    return output_images
