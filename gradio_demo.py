import argparse
import logging
import os

import gradio as gr
import numpy as np
import torch
import time
from PIL import Image
from skimage.color import lab2rgb
from typing import Optional, List

from src.synclight.inference import evaluate, get_model
from src.synclight.lightmap_io import load_lightmap as read_lightmap

# Configuration — set via env vars or CLI flags (see __main__ block)
MODEL_WEIGHTS_PATH = os.environ.get("SYNCLIGHT_MODEL_WEIGHTS", "davidserra9/synclight")
DEVICE = os.environ.get("SYNCLIGHT_DEVICE", "cuda")
TORCH_DTYPE = torch.bfloat16

os.environ["GRADIO_TEMP_DIR"] = ".gradio"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state
model = None
source_images = []
current_image_idx = 0
lightmap_data = None
click_positions = {}  # Dict mapping pixel coords to light properties
selected_output_idx = 0
model_load_time = None
inference_time = None


def load_model():
    """Load the model once"""
    global model, model_load_time
    if model is None:
        logger.info(f"Loading model from {MODEL_WEIGHTS_PATH}...")
        start_time = time.time()
        model = get_model(
            MODEL_WEIGHTS_PATH,
            torch_dtype=TORCH_DTYPE,
            device=DEVICE
        )
        model_load_time = time.time() - start_time
        logger.info(f"Model loaded successfully in {model_load_time:.2f}s")
    return model


def initialize_lightmap(height: int, width: int) -> np.ndarray:
    """Initialize empty 4-channel lightmap
    Channels normalized to [-1, 1] range (matching lightmap_creator.py format):
    [0] = on/off flag (0=off, 1=on)
    [1] = L (-1 to 1, where -1=black L=0, 0=mid L=50, 1=white L=100)
    [2] = A (-1 to 1, normalized from -128 to 127)
    [3] = B (-1 to 1, normalized from -128 to 127)
    """
    global lightmap_data
    lightmap_data = np.zeros((height, width, 4), dtype=np.float32)
    logger.info(f"Initialized lightmap with shape {lightmap_data.shape}")
    return lightmap_data


def create_pseudo_lightmap_display(lightmap: np.ndarray, click_positions: dict, circle_radius: int = 15) -> Image.Image:
    """Convert 4-channel lightmap to RGB for visualization with visible circles"""
    if lightmap is None or lightmap.size == 0:
        return Image.new("RGB", (256, 256), color=(128, 128, 128))
    
    height, width = lightmap.shape[:2]
    
    # Create grey background (128 = 0.5 normalized)
    rgb_display = np.ones((height, width, 3), dtype=np.uint8) * 128
    
    # Convert to PIL Image and draw circles
    img = Image.fromarray(rgb_display)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    
    # Draw circles from click_positions if available (manually placed lights)
    if click_positions:
        logger.info(f"=== create_pseudo_lightmap_display: Drawing from click_positions ({len(click_positions)} lights)")
        for (x, y), light_props in click_positions.items():
            on_off = light_props.get("on_off", 0)
            
            logger.info(f"  Click position ({x}, {y}): on_off={on_off}")
            
            if on_off < 0.5:
                # Light is off - draw black circle
                color = (0, 0, 0)
            else:
                # Light is on - convert LAB to RGB color
                # LAB values stored normalized to [-1, 1] range (lightmap_creator format)
                l_norm = light_props.get("l", 0.0)
                a_norm = light_props.get("a", 0.0)
                b_norm = light_props.get("b", 0.0)
                
                # Denormalize to LAB ranges: L=[0-100], A=[-128-127], B=[-128-127]
                # From lightmap_creator: L = (L_norm + 1) * 50, a = a_norm * 128, b = b_norm * 128
                l = (l_norm + 1.0) * 50.0
                a = a_norm * 128.0
                b = b_norm * 128.0
                
                logger.info(f"    Denormalized LAB: L={l:.1f}, A={a:.1f}, B={b:.1f}")
                
                # Create LAB image (1x1x3) with proper scaling for skimage
                lab_image = np.array([[[l, a, b]]], dtype=np.float64)
                
                try:
                    # lab2rgb expects float64 with L in 0-100, A and B in -128 to 127
                    rgb_color = lab2rgb(lab_image)[0, 0]
                    rgb_color = (rgb_color * 255).astype(np.uint8)
                    color = tuple(rgb_color.tolist())
                    logger.info(f"    ✓ LAB({l:.1f}, {a:.1f}, {b:.1f}) -> RGB{color}")
                except Exception as e:
                    logger.warning(f"    ✗ LAB conversion failed: {e}")
                    color = (128, 128, 128)
            
            # Draw circle
            try:
                draw.ellipse(
                    [x - circle_radius, y - circle_radius, x + circle_radius, y + circle_radius],
                    fill=color,
                    outline="white",
                    width=2
                )
                logger.info(f"    ✓ Circle drawn at ({x}, {y}) with color {color}")
            except Exception as ce:
                logger.error(f"    ✗ Error drawing circle: {ce}")
    else:
        # Draw circles from lightmap data (for loaded lightmaps)
        # Use numpy to find on pixels efficiently
        on_off_channel = lightmap[:, :, 0]
        
        # Find all pixels where on_off > 0.5 (lights that are on)
        on_mask = on_off_channel > 0.5
        on_positions = np.argwhere(on_mask)
        
        logger.info(f"=== create_pseudo_lightmap_display: Drawing from lightmap data ({len(on_positions)} lights, click_positions empty={len(click_positions)==0})")
        
        for y, x in on_positions:
            # Light is on - convert LAB to RGB color
            # Values are normalized to [-1, 1] range (lightmap_creator format)
            l_norm = lightmap[y, x, 1]
            a_norm = lightmap[y, x, 2]
            b_norm = lightmap[y, x, 3]
            
            # Denormalize to LAB ranges using lightmap_creator formula
            # L = (L_norm + 1) * 50, a = a_norm * 128, b = b_norm * 128
            l = (l_norm + 1.0) * 50.0
            a = a_norm * 128.0
            b = b_norm * 128.0
            
            # Create LAB image (1x1x3) with proper scaling for skimage
            lab_image = np.array([[[l, a, b]]], dtype=np.float64)
            
            try:
                # lab2rgb expects float64 with L in 0-100, A and B in -128 to 127
                rgb_color = lab2rgb(lab_image)[0, 0]
                rgb_color = (rgb_color * 255).astype(np.uint8)
                color = tuple(rgb_color.tolist())
                logger.debug(f"Pixel ({x}, {y}): LAB({l:.1f}, {a:.1f}, {b:.1f}) -> RGB{color}")
            except Exception as e:
                logger.warning(f"LAB conversion failed for L={l:.1f}, A={a:.1f}, B={b:.1f}: {e}")
                color = (128, 128, 128)
            
            # Draw circle
            draw.ellipse(
                [x - circle_radius, y - circle_radius, x + circle_radius, y + circle_radius],
                fill=color,
                outline="white",
                width=2
            )
    
    return img


def get_click_region_image(image: Image.Image, click_positions: dict) -> Image.Image:
    """Draw circles on the image showing clicked positions"""
    from PIL import ImageDraw
    
    if image is None:
        logger.warning("get_click_region_image: image is None")
        return None
    
    try:
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy)
        
        logger.info(f"=== get_click_region_image: Drawing {len(click_positions)} circles on image")
        logger.info(f"Click positions: {click_positions}")
        logger.info(f"Image size: {img_copy.size}")
        
        for (x, y), light_props in click_positions.items():
            on_off = light_props.get("on_off", 0)
            radius = 20
            
            logger.info(f"  Drawing circle at ({x}, {y}): on_off={on_off}, props={light_props}")
            
            # Color based on on/off status (now 0=off, 1=on)
            if on_off < 0.5:
                color = "red"  # Off = red
                outline_width = 3
            else:
                color = "green"  # On = green
                outline_width = 3
            
            # Draw circle
            try:
                draw.ellipse(
                    [x - radius, y - radius, x + radius, y + radius],
                    outline=color,
                    width=outline_width
                )
                logger.info(f"  ✓ Circle drawn at ({x}, {y}) with color {color}")
            except Exception as ce:
                logger.error(f"  ✗ Error drawing circle at ({x}, {y}): {ce}")
        
        return img_copy
    except Exception as e:
        logger.error(f"Error in get_click_region_image: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return image


def handle_first_image_click(evt: gr.SelectData) -> tuple[dict, str]:
    """Handle click on first image"""
    global lightmap_data, source_images
    
    if not source_images:
        return {}, "Error: No images loaded"
    
    if lightmap_data is None:
        # Initialize lightmap based on first image size
        h, w = source_images[0].size[::-1]  # PIL uses (width, height)
        initialize_lightmap(h, w)
        logger.info(f"Initialized lightmap for image size: {h}x{w}")
    
    try:
        x, y = evt.index
        logger.info(f"Click detected at position ({x}, {y}), evt.index type: {type(evt.index)}")
    except Exception as e:
        logger.error(f"Error parsing click coordinates: {e}, evt: {evt}")
        return {}, f"Error parsing click: {e}"
    
    # Store click position for now
    click_info = {"x": x, "y": y, "on_off": None}
    
    logger.info(f"Click info stored: {click_info}")
    
    return click_info, f"Position selected: ({x}, {y}) - Configure light properties above"


def apply_light_source(
    click_info: dict,
    light_on_off: str,
    l_intensity: float,
    a_color: float,
    b_color: float,
    circle_radius: int = 15
) -> tuple[Image.Image, Image.Image, str]:
    """Apply light source at clicked position"""
    global lightmap_data, source_images, click_positions
    
    logger.info(f"apply_light_source called with: click_info={click_info}, on_off={light_on_off}, LAB=({l_intensity}, {a_color}, {b_color})")
    
    if click_info is None:
        logger.error("click_info is None")
        return None, None, "Error: No position selected (click_info is None)"
    
    if not isinstance(click_info, dict):
        logger.error(f"click_info is not a dict, it's {type(click_info)}: {click_info}")
        return None, None, f"Error: Invalid click_info type: {type(click_info)}"
    
    if "x" not in click_info or "y" not in click_info:
        logger.error(f"click_info missing x or y: {click_info}")
        return None, None, f"Error: No position selected (missing x/y in {click_info})"
    
    if lightmap_data is None:
        logger.error("lightmap_data is None")
        return None, None, "Error: Lightmap not initialized"
    
    x, y = int(click_info["x"]), int(click_info["y"])
    logger.info(f"Parsed click position: x={x}, y={y}")
    logger.info(f"Lightmap shape: {lightmap_data.shape}")
    
    # Clamp to lightmap bounds
    x = max(0, min(x, lightmap_data.shape[1] - 1))
    y = max(0, min(y, lightmap_data.shape[0] - 1))
    
    # Normalize LAB values to [-1, 1] range (matching lightmap_creator.py format)
    # Input: L=[0-100], A=[-128-127], B=[-128-127]
    # Output: L_norm=[-1, 1], A_norm=[-1, 1], B_norm=[-1, 1]
    l_norm = (float(l_intensity) / 100.0) * 2.0 - 1.0  # [0-100] -> [0-1] -> [-1, 1]
    a_norm = float(a_color) / 128.0  # [-128-127] -> [-1, 1]
    b_norm = float(b_color) / 128.0  # [-128-127] -> [-1, 1]
    
    logger.info(f"Raw LAB input: L={l_intensity}, A={a_color}, B={b_color}")
    logger.info(f"Normalized LAB [-1,1]: L={l_norm:.3f}, A={a_norm:.3f}, B={b_norm:.3f}")
    
    if light_on_off == "off":
        # Light off: [0, 0, 0, 0]
        lightmap_data[y, x] = [0, 0, 0, 0]
        on_off_val = 0
        logger.info(f"Turned off light at ({x}, {y})")
    else:
        # Light on: [1, L_norm, A_norm, B_norm] (all 0-1 normalized)
        lightmap_data[y, x] = [1, l_norm, a_norm, b_norm]
        on_off_val = 1
        logger.info(f"Turned on light at ({x}, {y}) - LAB({l_intensity:.0f}, {a_color:.0f}, {b_color:.0f}) -> normalized({l_norm:.3f}, {a_norm:.3f}, {b_norm:.3f})")
    
    # Store click position (store normalized values [-1,1] for display, matching lightmap_creator format)
    click_positions[(x, y)] = {
        "on_off": on_off_val,
        "l": l_norm if on_off_val > 0 else 0.0,
        "a": a_norm if on_off_val > 0 else 0.0,
        "b": b_norm if on_off_val > 0 else 0.0
    }
    
    logger.info(f"Stored in click_positions: key=({x}, {y}), value={click_positions[(x, y)]}")
    logger.info(f"All click_positions: {click_positions}")
    logger.info(f"Lightmap value at ({x}, {y}): {lightmap_data[y, x]}")
    
    # Update displays
    try:
        first_image_with_circles = get_click_region_image(source_images[0], click_positions)
        logger.info("First image with circles updated")
    except Exception as e:
        logger.error(f"Error updating first image: {e}")
        return None, None, f"Error updating image: {e}"
    
    try:
        pseudo_lightmap = create_pseudo_lightmap_display(lightmap_data, click_positions, circle_radius)
        logger.info("Lightmap display updated")
    except Exception as e:
        logger.error(f"Error updating lightmap display: {e}")
        return None, None, f"Error updating lightmap: {e}"
    
    status = f"✓ Light source added at ({x}, {y}) - LAB({l_intensity:.0f}, {a_color:.0f}, {b_color:.0f})"
    logger.info(status)
    
    return first_image_with_circles, pseudo_lightmap, status


def run_inference_with_lightmap(num_inference_steps: int = 1):
    """Run inference with the created lightmap"""
    global model, source_images, lightmap_data, selected_output_idx, model_load_time, inference_time
    
    if not source_images:
        return None, None, None, "Error: No images loaded", "Error: No images loaded"
    
    if lightmap_data is None or lightmap_data.sum() == 0:
        return None, None, None, "Error: No light sources defined in lightmap", "Error: No light sources defined"
    
    try:
        # DEBUG: Show what we're about to pass to inference
        logger.info("=== INFERENCE Lightmap ===")
        logger.info(f"Shape: {lightmap_data.shape}, Dtype: {lightmap_data.dtype}")
        on_mask = lightmap_data[:,:,0] > 0.5
        if on_mask.any():
            light_pixels = lightmap_data[on_mask]
            logger.info(f"Num lights: {len(light_pixels)}")
            logger.info(f"First light: {light_pixels[0]}")
            logger.info(f"Min/max per channel:")
            for ch in range(4):
                logger.info(f"  Ch {ch}: min={lightmap_data[:,:,ch].min():.3f}, max={lightmap_data[:,:,ch].max():.3f}")
        else:
            logger.info("WARNING: No lights found!")
        
        # Record model load time if not already loaded
        model_start = time.time()
        model = load_model()
        if model_load_time:
            model_status = f"✓ Model loaded in {model_load_time:.2f}s"
        else:
            model_status = "✓ Model already loaded"
        
        logger.info(f"Running inference with {len(source_images)} images and lightmap")
        
        # Run inference with timing
        inference_start = time.time()
        output_images = evaluate(
            model,
            source_images,
            lightmap_image=lightmap_data,
            num_sampling_steps=num_inference_steps
        )
        inference_time = time.time() - inference_start
        
        output_pil_images = [
            img if isinstance(img, Image.Image) else Image.fromarray(img)
            for img in output_images
        ]
        
        selected_output_idx = 0
        
        # Create labels for output selector radio button
        output_labels = [f"Output {i+1}" for i in range(len(output_pil_images))]
        
        inference_status = f"✓ Generated {len(output_pil_images)} images in {inference_time:.2f}s"
        
        # Return first output + thumbnails placeholder
        return (
            output_pil_images[0],
            output_pil_images,
            inference_status,
            gr.update(choices=output_labels, value="Output 1"),
            model_status
        )
    
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return None, None, f"Error: {str(e)}", None, f"Error: {str(e)}"


def select_thumbnail(label: str, output_images: List[Image.Image]) -> tuple[Image.Image, str]:
    """Select an output image from thumbnails"""
    global selected_output_idx
    
    if output_images is None or label is None:
        return None, "Invalid selection"
    
    # Extract index from label (e.g., "Output 1" -> 0)
    try:
        idx = int(label.split()[-1]) - 1
        if idx < 0 or idx >= len(output_images):
            return None, "Invalid selection"
    except (ValueError, IndexError):
        return None, "Invalid selection"
    
    selected_output_idx = idx
    return output_images[idx], f"Selected output {idx + 1}"


def reset_all():
    """Reset all state except the loaded model"""
    global source_images, lightmap_data, click_positions, current_image_idx
    
    # Clear all state
    source_images = []
    lightmap_data = None
    click_positions = {}
    current_image_idx = 0
    
    logger.info("Reset all state (model kept loaded)")
    
    # Return cleared UI elements
    return (
        None,  # first_image_display
        None,  # lightmap_display
        gr.update(choices=[], value=0),  # image_selector
        "Ready",  # load_status
        "Ready",  # lightmap_load_status
        None,  # main_output
        gr.update(choices=[], value=None),  # output_selector
        "No output selected"  # thumbnail_status
    )


def find_example_lightmap(example_num: int) -> Optional[str]:
    """Path of the lightmap of an example (.npy or 16-bit .png), or None"""
    for suffix in ("_1.npy", ".npy", "_1.png", ".png"):
        path = f"input_images/example_{example_num}_0_lightmap{suffix}"
        if os.path.exists(path):
            return path
    return None


def load_npy_lightmap(lightmap_file) -> tuple[Image.Image, str]:
    """Load a pre-existing lightmap from a .npy or 16-bit .png file"""
    global lightmap_data, click_positions, source_images
    
    if lightmap_file is None:
        return None, "Error: No lightmap file provided"
    
    try:
        # Load the lightmap (.npy or 16-bit .png)
        loaded_lightmap = read_lightmap(lightmap_file.name)
        
        # Validate lightmap format (should be 4-channel)
        if loaded_lightmap.ndim != 3 or loaded_lightmap.shape[2] != 4:
            return None, f"Error: Lightmap must be 4-channel, got shape {loaded_lightmap.shape}"
        
        # DEBUG: Print unique values for each channel
        logger.info("=== LOADED Lightmap Channel Values ===")
        logger.info(f"Activation (Ch 0) unique values: {np.unique(loaded_lightmap[:,:,0])}")
        logger.info(f"L (Ch 1) unique values: {np.unique(loaded_lightmap[:,:,1])}")
        logger.info(f"A (Ch 2) unique values: {np.unique(loaded_lightmap[:,:,2])}")
        logger.info(f"B (Ch 3) unique values: {np.unique(loaded_lightmap[:,:,3])}")
        
        # Find and print actual light values
        on_mask = loaded_lightmap[:,:,0] > 0.5
        if on_mask.any():
            light_pixels = loaded_lightmap[on_mask]
            logger.info(f"Found {len(light_pixels)} light pixels")
            activation = light_pixels[0, 0]
            l_val = light_pixels[0, 1]
            a_val = light_pixels[0, 2]
            b_val = light_pixels[0, 3]
            logger.info(f"First light values: Activation={activation:.3f}, L={l_val:.3f}, A={a_val:.3f}, B={b_val:.3f}")
            logger.info(f"All unique light tuples: {np.unique(light_pixels, axis=0)}")
        else:
            logger.info("No lights found (all activation values <= 0.5)")
        
        # Reshape to match first image size if images are loaded
        if source_images:
            target_height, target_width = source_images[0].size[::-1]  # PIL uses (width, height)
            current_height, current_width = loaded_lightmap.shape[:2]
            
            if (current_height, current_width) != (target_height, target_width):
                logger.info(f"Resizing lightmap from {loaded_lightmap.shape[:2]} to ({target_height}, {target_width})")
                
                # Resize each channel separately
                resized_lightmap = np.zeros((target_height, target_width, 4), dtype=np.float32)
                for channel in range(4):
                    channel_img = Image.fromarray(
                        ((loaded_lightmap[:, :, channel] + 128) * 255 / 256).astype(np.uint8)
                    )
                    resized = channel_img.resize((target_width, target_height), Image.Resampling.LANCZOS)
                    resized_lightmap[:, :, channel] = np.array(resized).astype(np.float32) * 256 / 255 - 128
                
                loaded_lightmap = resized_lightmap
        
        # Set the global lightmap data
        lightmap_data = loaded_lightmap
        
        # Clear click positions from previous session
        click_positions = {}
        
        # DEBUG: Show what will be passed to inference
        logger.info("=== FINAL Lightmap (to be passed to inference) ===")
        logger.info(f"Shape: {lightmap_data.shape}")
        logger.info(f"Dtype: {lightmap_data.dtype}")
        on_mask_final = lightmap_data[:,:,0] > 0.5
        if on_mask_final.any():
            light_pixels_final = lightmap_data[on_mask_final]
            logger.info(f"Num lights: {len(light_pixels_final)}")
            logger.info(f"First light: {light_pixels_final[0]}")
        else:
            logger.info("No lights in final lightmap!")
        
        # Create pseudo lightmap visualization
        pseudo_lightmap = create_pseudo_lightmap_display(lightmap_data, click_positions, 15)
        
        logger.info(f"Loaded lightmap with shape {lightmap_data.shape}")
        
        return pseudo_lightmap, f"✓ Loaded lightmap with shape {lightmap_data.shape}"
    
    except Exception as e:
        logger.error(f"Error loading lightmap: {e}")
        return None, f"Error: {str(e)}"


def load_input_images(image_files) -> tuple[List[Image.Image], str]:
    """Load all input images"""
    global source_images, current_image_idx
    
    if not image_files:
        return None, None, None, "Error: No images provided"
    
    try:
        source_images = []
        for img_file in image_files:
            img = Image.open(img_file.name).convert("RGB")
            source_images.append(img)
        
        current_image_idx = 0
        logger.info(f"Loaded {len(source_images)} images")
        
        return (
            source_images[0],
            None,
            gr.update(choices=list(range(len(source_images))), value=0),
            f"✓ Loaded {len(source_images)} images"
        )
    except Exception as e:
        logger.error(f"Error loading images: {e}")
        return None, None, gr.update(choices=[]), f"Error: {str(e)}"


def load_example_lightmap(example_num: int) -> tuple[Image.Image, str]:
    """Load lightmap for a specific example"""
    global lightmap_data, click_positions
    
    try:
        lightmap_path = find_example_lightmap(example_num)
        if lightmap_path is None:
            return None, f"Error: Lightmap not found for example {example_num}"
        
        # Load the lightmap
        loaded_lightmap = read_lightmap(lightmap_path)
        
        if loaded_lightmap.ndim != 3 or loaded_lightmap.shape[2] != 4:
            return None, f"Error: Lightmap must be 4-channel, got shape {loaded_lightmap.shape}"
        
        lightmap_data = loaded_lightmap
        click_positions = {}
        
        # Create pseudo lightmap visualization
        pseudo_lightmap = create_pseudo_lightmap_display(lightmap_data, click_positions, 15)
        
        logger.info(f"Loaded example {example_num} lightmap with shape {lightmap_data.shape}")
        
        return pseudo_lightmap, f"✓ Loaded example {example_num} lightmap"
    
    except Exception as e:
        logger.error(f"Error loading example lightmap: {e}")
        return None, f"Error: {str(e)}"


def load_example_images(example_num: int) -> tuple[Image.Image, Image.Image, str, str]:
    """Load ALL example images and lightmap as if they were uploaded"""
    global source_images, lightmap_data, click_positions, current_image_idx
    
    try:
        import os
        import re
        
        # Load all images from the example by pattern matching
        source_images = []
        
        # Get all files matching pattern example_X_* where X is the example number
        input_dir = "input_images"
        all_files = os.listdir(input_dir) if os.path.exists(input_dir) else []
        
        # Filter files matching this example and sort them
        pattern = f"example_{example_num}_"
        matching_files = [f for f in all_files if f.startswith(pattern) and (f.endswith('.png') or f.endswith('.jpg'))]
        
        # Sort by the numeric part after example_X_
        def extract_sort_key(filename):
            # Extract the number after "example_X_" (e.g., "0" from "example_1_0_ref.png")
            match = re.search(r'example_\d+_(\d+)', filename)
            if match:
                return int(match.group(1))
            return float('inf')
        
        matching_files.sort(key=extract_sort_key)
        
        if not matching_files:
            return None, None, "Error: No example images found", "Error: Lightmap not found"
        
        # Load all matching images
        for filename in matching_files:
            filepath = os.path.join(input_dir, filename)
            try:
                img = Image.open(filepath).convert("RGB")
                source_images.append(img)
                logger.info(f"Loaded: {filename}")
            except Exception as e:
                logger.warning(f"Failed to load {filename}: {e}")
        
        if not source_images:
            return None, None, "Error: Could not load any images", "Error: Lightmap not found"
        
        current_image_idx = 0
        
        # Load the lightmap
        lightmap_path = find_example_lightmap(example_num)
        
        if lightmap_path is None:
            pseudo_lightmap = Image.new("RGB", (256, 256), color=(128, 128, 128))
            lightmap_status = f"Error: Lightmap not found"
        else:
            # Load the lightmap
            loaded_lightmap = read_lightmap(lightmap_path)
            
            if loaded_lightmap.ndim != 3 or loaded_lightmap.shape[2] != 4:
                pseudo_lightmap = Image.new("RGB", (256, 256), color=(128, 128, 128))
                lightmap_status = f"Error: Lightmap must be 4-channel"
            else:
                lightmap_data = loaded_lightmap
                click_positions = {}
                
                # Create pseudo lightmap visualization
                pseudo_lightmap = create_pseudo_lightmap_display(lightmap_data, click_positions, 15)
                lightmap_status = f"✓ Loaded example {example_num} ({len(source_images)} images) with lightmap"
        
        image_status = f"✓ Loaded example {example_num} (reference image)"
        logger.info(f"Loaded example {example_num} images and lightmap")
        
        return source_images[0], pseudo_lightmap, image_status, lightmap_status
    
    except Exception as e:
        logger.error(f"Error loading example images: {e}")
        return None, None, f"Error: {str(e)}", f"Error: {str(e)}"


# Create Gradio interface
with gr.Blocks(title="SyncLight", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# SyncLight")
    gr.Markdown("Design custom lighting by clicking on the first image and configuring light sources")
    
    with gr.Row():
        # Left column: Input images and examples
        with gr.Column(scale=1):
            gr.Markdown("### Input Images")
            
            image_input = gr.File(
                label="Upload Images",
                file_count="multiple",
                file_types=["image"]
            )
            
            load_images_btn = gr.Button("Load Images", variant="primary")
            load_status = gr.Textbox(label="Status", interactive=False, value="Ready")
            
            clear_all_btn = gr.Button("🔄 Clear All", variant="stop", size="sm")
            
            # Display first image
            first_image_display = gr.Image(
                label="Image Preview",
                type="pil",
                interactive=False
            )
            
            gr.Markdown("Example Images:")
            image_selector = gr.Dropdown(
                label="Select Image",
                choices=[],
                value=0,
                interactive=True
            )
            
            # Examples section in left column
            gr.Markdown("---")
            gr.Markdown("### Example Gallery")
            gr.Markdown("*Click 'Load' button to load example*")
            
            # Example 1 - all in one row
            with gr.Group():
                gr.Markdown("**Example 1**")
                with gr.Row():
                    gr.Image("input_images/example_1_0_ref.png", label="Ref", scale=1, interactive=False)
                    gr.Image("input_images/example_1_1.png", label="View 2", scale=1, interactive=False)
                    gr.Image("input_images/example_1_2.png", label="View 3", scale=1, interactive=False)
                    gr.Image("input_images/example_1_3.png", label="View 4", scale=1, interactive=False)
                    gr.Image("input_images/example_1_4.png", label="View 5", scale=1, interactive=False)
                load_example_1_btn = gr.Button("📥 Load Example 1", size="lg", variant="primary")
            
            # Example 2 - all in one row
            with gr.Group():
                gr.Markdown("**Example 2**")
                with gr.Row():
                    gr.Image("input_images/example_2_0_ref.png", label="Ref", scale=1, interactive=False)
                    gr.Image("input_images/example_2_1.png", label="View 2", scale=1, interactive=False)
                load_example_2_btn = gr.Button("📥 Load Example 2", size="lg", variant="primary")
            
            # Example 3 - all in one row
            with gr.Group():
                gr.Markdown("**Example 3**")
                with gr.Row():
                    gr.Image("input_images/example_3_0_ref.jpg", label="Ref", scale=1, interactive=False)
                    gr.Image("input_images/example_3_1.jpg", label="View 2", scale=1, interactive=False)
                    gr.Image("input_images/example_3_2.jpg", label="View 3", scale=1, interactive=False)
                load_example_3_btn = gr.Button("📥 Load Example 3", size="lg", variant="primary")
            
            # Example 4 - all in one row
            with gr.Group():
                gr.Markdown("**Example 4**")
                with gr.Row():
                    gr.Image("input_images/example_4_0_ref.png", label="Ref", scale=1, interactive=False)
                    gr.Image("input_images/example_4_1.png", label="View 2", scale=1, interactive=False)
                load_example_4_btn = gr.Button("📥 Load Example 4", size="lg", variant="primary")
            
            
        # Middle column: Lightmap upload and visualization
        with gr.Column(scale=1):
            gr.Markdown("### Upload Pre-made Lightmap")
            
            lightmap_input = gr.File(
                label="Upload Lightmap (.npy or .png)",
                file_types=[".npy", ".png"]
            )
            
            load_lightmap_btn = gr.Button("Load Lightmap", variant="primary")
            lightmap_load_status = gr.Textbox(label="Lightmap Status", interactive=False, value="Ready")
            
            gr.Markdown("### Pseudo Lightmap Visualization")
            lightmap_display = gr.Image(
                label="Loaded Lightmap (Black=Off, Colored=On)",
                type="pil",
                interactive=False
            )
            
        
        # Right column: Output
        with gr.Column(scale=1):
            gr.Markdown("### Run Inference")
            
            num_steps = gr.Slider(
                label="Inference Steps",
                minimum=1,
                maximum=50,
                value=1,
                step=1
            )
            
            run_inference_btn = gr.Button("Generate Output", variant="primary", size="lg")
            
            model_status = gr.Textbox(
                label="Model Status",
                interactive=False,
                value="Ready"
            )
            
            inference_status = gr.Textbox(
                label="Generation Status",
                interactive=False,
                value="Ready"
            )
            
            gr.Markdown("### Output Images")
            main_output = gr.Image(
                label="Main Output",
                type="pil",
                interactive=False
            )
            
            gr.Markdown("Other outputs (click to select):")
            
            # Store all output images
            output_images_state = gr.State()
            
            # Create thumbnail gallery-like interface using checkboxgroup or radio
            output_selector = gr.Radio(
                label="Select Output",
                choices=[],
                interactive=True
            )
            
            thumbnail_status = gr.Textbox(
                label="Selected",
                interactive=False,
                value="No output selected"
            )
    
    # Event handlers
    load_images_btn.click(
        fn=load_input_images,
        inputs=[image_input],
        outputs=[
            first_image_display,
            lightmap_display,
            image_selector,
            load_status
        ]
    )
    
    load_lightmap_btn.click(
        fn=load_npy_lightmap,
        inputs=[lightmap_input],
        outputs=[lightmap_display, lightmap_load_status]
    )
    
    clear_all_btn.click(
        fn=reset_all,
        outputs=[
            first_image_display,
            lightmap_display,
            image_selector,
            load_status,
            lightmap_load_status,
            main_output,
            output_selector,
            thumbnail_status
        ]
    )
    
    run_inference_btn.click(
        fn=run_inference_with_lightmap,
        inputs=[num_steps],
        outputs=[main_output, output_images_state, inference_status, output_selector, model_status]
    )
    
    output_selector.change(
        fn=select_thumbnail,
        inputs=[output_selector, output_images_state],
        outputs=[main_output, thumbnail_status]
    )
    
    # Load example by clicking button
    load_example_1_btn.click(
        fn=load_example_images,
        inputs=gr.Number(value=1, visible=False),
        outputs=[first_image_display, lightmap_display, load_status, lightmap_load_status]
    )
    
    load_example_2_btn.click(
        fn=load_example_images,
        inputs=gr.Number(value=2, visible=False),
        outputs=[first_image_display, lightmap_display, load_status, lightmap_load_status]
    )
    
    load_example_3_btn.click(
        fn=load_example_images,
        inputs=gr.Number(value=3, visible=False),
        outputs=[first_image_display, lightmap_display, load_status, lightmap_load_status]
    )
    
    load_example_4_btn.click(
        fn=load_example_images,
        inputs=gr.Number(value=4, visible=False),
        outputs=[first_image_display, lightmap_display, load_status, lightmap_load_status]
    )
    
    # Help section
    gr.Markdown("""
    ## How to Use:
    
    ### Step 1: Load Images
    1. Click "Upload Images" and select 2+ images
    2. Click "Load Images" to load them
    3. The first image displays as a preview
    4. Use the dropdown to view other example images
    
    ### Step 2: Load Pre-made Lightmap
    1. Prepare a 4-channel lightmap .npy file using lightmap_creator.py
    2. Click "Upload Lightmap (.npy or .png)"
    3. Click "Load Lightmap" to load it
    4. The lightmap visualization displays (colored circles = on lights, black = off lights)
    
    ### Step 3: Generate Output
    1. Click "Generate Output" to run inference
    2. The output images will display
    3. Click on output images to preview them
    
    ### Lightmap Format ([-1, 1] normalized, matching lightmap_creator.py):
    - Channel 0: 0 (off) or 1 (on)
    - Channel 1: L value (-1 to 1, converted to 0-100 scale)
    - Channel 2: A value (-1 to 1, converted to -128-127 scale)
    - Channel 3: B value (-1 to 1, converted to -128-127 scale)
    """)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SyncLight Gradio demo")
    parser.add_argument("--model_weights", type=str, default=MODEL_WEIGHTS_PATH,
                        help="Local weights directory or Hugging Face Hub model name (default: davidserra9/synclight)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    MODEL_WEIGHTS_PATH = args.model_weights
    DEVICE = args.device
    demo.launch(share=args.share, server_name="0.0.0.0", server_port=args.port)
