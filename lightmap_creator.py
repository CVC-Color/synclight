#!/usr/bin/env python3
"""
Interactive Lightmap Editor

Opens an image and allows you to click to place/select lights and modify their:
- Position (click to place new lights or select existing)
- Intensity (on/off or dimming)
- Color (via ab color space picker with L=100)

Generates a numpy file with the differential lightmap.

Usage:
    python interactive_lightmap_editor.py --image path/to/image.png
    python interactive_lightmap_editor.py --image path/to/image.exr
    python interactive_lightmap_editor.py --image path/to/image.CR2
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, RadioButtons
from matplotlib.patches import Circle
import argparse
import os
from PIL import Image


MAX_IMAGE_SIZE = 1280


def resize_image(img, max_size=MAX_IMAGE_SIZE):
    """Resize image so the largest side is at most max_size pixels."""
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img
    
    if h > w:
        new_h = max_size
        new_w = int(w * max_size / h)
    else:
        new_w = max_size
        new_h = int(h * max_size / w)
    
    # Convert to PIL for high-quality resizing
    if img.dtype == np.float32 or img.dtype == np.float64:
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    else:
        img_uint8 = img
    
    pil_img = Image.fromarray(img_uint8)
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    resized = np.array(pil_img).astype(np.float32) / 255.0
    
    return resized


def load_image(path):
    """Load image from various formats (PNG, EXR, RAW)."""
    ext = os.path.splitext(path)[1].lower()
    
    if ext in ['.exr']:
        try:
            import OpenEXR
            with OpenEXR.File(path) as f:
                channels = f.channels()
                if 'ViewLayer.Combined.R' in channels:
                    r = channels['ViewLayer.Combined.R'].pixels
                    g = channels['ViewLayer.Combined.G'].pixels
                    b = channels['ViewLayer.Combined.B'].pixels
                elif 'R' in channels:
                    r = channels['R'].pixels
                    g = channels['G'].pixels
                    b = channels['B'].pixels
                else:
                    keys = list(channels.keys())[:3]
                    r = channels[keys[0]].pixels
                    g = channels[keys[1]].pixels
                    b = channels[keys[2]].pixels
                img = np.stack([r, g, b], axis=-1)
                img = np.clip(img / (img + 1), 0, 1)  # Reinhard tone mapping
                return resize_image(img)
        except ImportError:
            import imageio
            img = imageio.imread(path)
            if img.dtype != np.uint8:
                img = np.clip(img / (img + 1), 0, 1)
            else:
                img = img / 255.0
            return resize_image(img[..., :3])
    
    elif ext in ['.cr2', '.nef', '.arw', '.dng', '.raw']:
        try:
            import rawpy
            with rawpy.imread(path) as raw:
                img = raw.postprocess()
            return resize_image(img.astype(np.float32) / 255.0)
        except ImportError:
            raise ImportError("rawpy required for RAW files: pip install rawpy")
    
    else:
        img = np.array(Image.open(path).convert('RGB'))
        return resize_image(img.astype(np.float32) / 255.0)


def lab_to_rgb(L, a, b):
    """
    Convert LAB to RGB.
    L: [0, 100]
    a, b: [-128, 127] approximately
    Returns RGB in [0, 1], clipped.
    """
    # LAB to XYZ
    fy = (L + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200
    
    delta = 6/29
    
    def f_inv(t):
        mask = t > delta
        return np.where(mask, t**3, 3 * delta**2 * (t - 4/29))
    
    # D65 white point
    xyz_n = np.array([0.95047, 1.0, 1.08883])
    
    x = xyz_n[0] * f_inv(fx)
    y = xyz_n[1] * f_inv(fy)
    z = xyz_n[2] * f_inv(fz)
    
    # XYZ to linear RGB
    M_inv = np.array([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252]
    ])
    
    xyz = np.stack([x, y, z], axis=-1)
    rgb_linear = xyz @ M_inv.T
    
    # Linear to sRGB
    def gamma(c):
        mask = c > 0.0031308
        return np.where(mask, 1.055 * np.power(np.maximum(c, 0), 1/2.4) - 0.055, 12.92 * c)
    
    rgb = gamma(rgb_linear)
    return np.clip(rgb, 0, 1)


def lab_normalized_to_rgb(L_norm, a_norm, b_norm):
    """
    Convert normalized LAB [-1, 1] to RGB [0, 1].
    L_norm: [-1, 1] -> [0, 100]
    a_norm, b_norm: [-1, 1] -> [-128, 128]
    """
    L = (L_norm + 1) * 50  # [-1, 1] -> [0, 100]
    a = a_norm * 128       # [-1, 1] -> [-128, 128]
    b = b_norm * 128       # [-1, 1] -> [-128, 128]
    return lab_to_rgb(L, a, b)


def rgb_to_lab_normalized(rgb):
    """Convert RGB [0,1] to normalized LAB where all channels are in [-1, 1]."""
    rgb = np.asarray(rgb)
    
    mask = rgb > 0.04045
    rgb_linear = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    xyz = rgb_linear @ M.T
    
    xyz_n = np.array([0.95047, 1.0, 1.08883])
    xyz_norm = xyz / xyz_n
    
    delta = 6/29
    mask = xyz_norm > delta**3
    f = np.where(mask, xyz_norm ** (1/3), xyz_norm / (3 * delta**2) + 4/29)
    
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    
    L_norm = (L / 50.0) - 1.0
    a_norm = np.clip(a / 128.0, -1, 1)
    b_norm = np.clip(b / 128.0, -1, 1)
    
    return np.stack([L_norm, a_norm, b_norm], axis=-1)


def create_ab_colorspace_image(size=256, L=100):
    """
    Create an image showing the ab color space at a given L value.
    a: horizontal axis (-128 to 128)
    b: vertical axis (-128 to 128)
    """
    a_range = np.linspace(-128, 128, size)
    b_range = np.linspace(128, -128, size)  # Flip so positive b is at top
    
    aa, bb = np.meshgrid(a_range, b_range)
    LL = np.full_like(aa, L)
    
    rgb = lab_to_rgb(LL, aa, bb)
    
    # Mark out-of-gamut colors with black
    out_of_gamut = (rgb < 0).any(axis=-1) | (rgb > 1).any(axis=-1)
    rgb[out_of_gamut] = 0
    
    return rgb


def kelvin_to_rgb(kelvin):
    """Convert color temperature in Kelvin to RGB values."""
    temp = kelvin / 100.0
    
    if temp <= 66:
        red = 255
    else:
        red = temp - 60
        red = 329.698727446 * (red ** -0.1332047592)
        red = max(0, min(255, red))
    
    if temp <= 66:
        green = temp
        green = 99.4708025861 * np.log(green) - 161.1195681661
        green = max(0, min(255, green))
    else:
        green = temp - 60
        green = 288.1221695283 * (green ** -0.0755148492)
        green = max(0, min(255, green))
    
    if temp >= 66:
        blue = 255
    elif temp <= 19:
        blue = 0
    else:
        blue = temp - 10
        blue = 138.5177312231 * np.log(blue) - 305.0447927307
        blue = max(0, min(255, blue))
    
    return np.array([red, green, blue]) / 255.0


class InteractiveLightmapEditor:
    def __init__(self, image_path, default_radius=30):
        self.image_path = image_path
        self.default_radius = default_radius
        
        print(f"Loading image: {image_path}")
        self.base_image = load_image(image_path)
        self.H, self.W = self.base_image.shape[:2]
        print(f"Image size: {self.W}x{self.H}")
        
        # Lights: list of dicts {center, radius, intensity, color, action, a_norm, b_norm}
        # OR scribbles: list of dicts {points, intensity, color, action, a_norm, b_norm}
        self.lights = []
        self.selected_light = None
        self.draw_mode = 'circle'  # 'circle' or 'scribble'
        self.is_drawing = False
        self.current_scribble_points = []
        
        # Current settings - store ab values normalized [-1, 1]
        self.current_intensity = 1.0
        self.current_a_norm = 0.0  # White has a=0, b=0
        self.current_b_norm = 0.0
        self.current_color = np.array([1.0, 1.0, 1.0])  # White
        self.current_action = 'on'
        self.color_mode = 'white'
        self.current_temperature = 6500
        
        # ab color picker image
        self.ab_picker_size = 200
        self.ab_image = create_ab_colorspace_image(self.ab_picker_size, L=100)
        
        self.setup_figure()
        
    def setup_figure(self):
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.suptitle('Circle: Left-click/drag | Scribble: Click-drag to draw, Right-click: Delete | Scroll: Resize', fontsize=11)
        
        # Main image
        self.ax_image = self.fig.add_axes([0.03, 0.25, 0.50, 0.65])
        self.ax_image.set_title(f'{os.path.basename(self.image_path)}')
        self.image_display = self.ax_image.imshow(self.base_image)
        self.ax_image.axis('off')
        
        # Lightmap preview (ab channels as RGB)
        self.ax_lightmap = self.fig.add_axes([0.55, 0.50, 0.20, 0.40])
        self.ax_lightmap.set_title('Lightmap (ab→RGB, L=100)')
        self.lightmap_display = self.ax_lightmap.imshow(np.zeros((self.H, self.W, 3)))
        self.ax_lightmap.axis('off')
        
        # ab Color Picker
        self.ax_ab_picker = self.fig.add_axes([0.78, 0.50, 0.20, 0.40])
        self.ax_ab_picker.set_title('Click to pick color (L=100)')
        self.ab_picker_display = self.ax_ab_picker.imshow(self.ab_image, extent=[-1, 1, -1, 1])
        self.ax_ab_picker.set_xlabel('a (green-red)')
        self.ax_ab_picker.set_ylabel('b (blue-yellow)')
        self.ax_ab_picker.axhline(0, color='white', linewidth=0.5, alpha=0.5)
        self.ax_ab_picker.axvline(0, color='white', linewidth=0.5, alpha=0.5)
        
        # Marker for current ab selection
        self.ab_marker, = self.ax_ab_picker.plot([0], [0], 'ko', markersize=10, markeredgecolor='white', markeredgewidth=2)
        
        # Info panel
        self.ax_info = self.fig.add_axes([0.55, 0.25, 0.43, 0.22])
        self.ax_info.axis('off')
        self.info_text = self.ax_info.text(0.02, 0.95, 'Click to add lights',
                                            transform=self.ax_info.transAxes,
                                            verticalalignment='top', fontsize=9,
                                            family='monospace')
        
        # Action buttons
        self.ax_action = self.fig.add_axes([0.03, 0.05, 0.10, 0.15])
        self.radio_action = RadioButtons(self.ax_action, ('Turn ON', 'Turn OFF'))
        self.radio_action.on_clicked(self.on_action_change)
        
        # Intensity slider
        self.ax_intensity = self.fig.add_axes([0.18, 0.15, 0.25, 0.03])
        self.slider_intensity = Slider(self.ax_intensity, 'Intensity', 0.0, 1.0, valinit=1.0)
        self.slider_intensity.on_changed(self.on_intensity_change)
        
        # Radius slider
        self.ax_radius = self.fig.add_axes([0.18, 0.10, 0.25, 0.03])
        self.slider_radius = Slider(self.ax_radius, 'Radius', 5, 150, valinit=self.default_radius)
        self.slider_radius.on_changed(self.on_radius_change)
        
        # Color mode selection
        self.ax_color_mode = self.fig.add_axes([0.48, 0.05, 0.12, 0.15])
        self.radio_color = RadioButtons(self.ax_color_mode, ('White', 'Temperature', 'ab Picker'))
        self.radio_color.on_clicked(self.on_color_mode_change)
        
        # Draw mode selection
        self.ax_draw_mode = self.fig.add_axes([0.62, 0.05, 0.10, 0.12])
        self.radio_draw_mode = RadioButtons(self.ax_draw_mode, ('Circle', 'Scribble'))
        self.radio_draw_mode.on_clicked(self.on_draw_mode_change)
        
        # Temperature slider
        self.ax_temp = self.fig.add_axes([0.65, 0.15, 0.30, 0.03])
        self.slider_temp = Slider(self.ax_temp, 'Temp (K)', 2700, 10000, valinit=6500)
        self.slider_temp.on_changed(self.on_temperature_change)
        
        # Current color preview
        self.ax_color_preview = self.fig.add_axes([0.65, 0.05, 0.08, 0.08])
        self.ax_color_preview.set_title('Color', fontsize=8)
        self.color_preview = self.ax_color_preview.imshow(np.ones((10, 10, 3)))
        self.ax_color_preview.axis('off')
        
        # Buttons
        self.ax_btn_clear = self.fig.add_axes([0.03, 0.20, 0.08, 0.04])
        self.btn_clear = Button(self.ax_btn_clear, 'Clear All')
        self.btn_clear.on_clicked(self.on_clear)
        
        self.ax_btn_save = self.fig.add_axes([0.12, 0.20, 0.10, 0.04])
        self.btn_save = Button(self.ax_btn_save, 'Save NPY')
        self.btn_save.on_clicked(self.on_save)
        
        self.light_artists = []
        
        # Connect events
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)
        
        self.update_display()
        
    def on_click(self, event):
        # Handle click on ab picker
        if event.inaxes == self.ax_ab_picker and event.button == 1:
            self.on_ab_picker_click(event)
            return
        
        # Handle click on main image
        if event.inaxes != self.ax_image:
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        if self.draw_mode == 'scribble':
            if event.button == 1:  # Left click - start drawing
                self.is_drawing = True
                self.current_scribble_points = [(x, y)]
            elif event.button == 3:  # Right click - delete
                self.delete_light_at(x, y)
                self.update_display()
        else:  # circle mode
            if event.button == 3:  # Right click - delete
                self.delete_light_at(x, y)
            else:  # Left click
                existing = self.find_light_at(x, y)
                if existing is not None:
                    self.select_light(existing)
                else:
                    self.add_light(x, y)
            
            self.update_display()
    
    def on_release(self, event):
        """Handle mouse release for scribble mode."""
        if not self.is_drawing or self.draw_mode != 'scribble':
            return
        
        if event.inaxes != self.ax_image:
            self.is_drawing = False
            self.current_scribble_points = []
            return
        
        self.is_drawing = False
        
        if len(self.current_scribble_points) > 2:
            self.add_scribble(self.current_scribble_points)
            self.update_display()
        
        self.current_scribble_points = []
    
    def on_motion(self, event):
        """Track mouse motion for scribble drawing."""
        if not self.is_drawing or self.draw_mode != 'scribble':
            return
        
        if event.inaxes != self.ax_image:
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        self.current_scribble_points.append((x, y))
        
        # Draw live preview
        self.update_display()
    
    def on_ab_picker_click(self, event):
        """Handle click on ab color picker."""
        a_norm = event.xdata
        b_norm = event.ydata
        
        if a_norm is None or b_norm is None:
            return
        
        # Clamp to [-1, 1]
        a_norm = np.clip(a_norm, -1, 1)
        b_norm = np.clip(b_norm, -1, 1)
        
        self.current_a_norm = a_norm
        self.current_b_norm = b_norm
        
        # Convert to RGB for display (using L=100)
        self.current_color = lab_normalized_to_rgb(1.0, a_norm, b_norm)
        
        # Set color mode to ab picker
        self.color_mode = 'ab picker'
        self.radio_color.set_active(2)
        
        # Update selected light if any
        if self.selected_light is not None:
            self.lights[self.selected_light]['color'] = self.current_color.copy()
            self.lights[self.selected_light]['a_norm'] = a_norm
            self.lights[self.selected_light]['b_norm'] = b_norm
        
        self.update_display()
    
    def on_scroll(self, event):
        """Scroll to resize selected light."""
        if self.selected_light is None:
            return
        
        light = self.lights[self.selected_light]
        delta = 5 if event.button == 'up' else -5
        light['radius'] = max(5, min(200, light['radius'] + delta))
        self.slider_radius.set_val(light['radius'])
        self.update_display()
    
    def find_light_at(self, x, y):
        for i, light in enumerate(self.lights):
            if 'center' in light:  # Circle mode
                cx, cy = light['center']
                if np.sqrt((x - cx)**2 + (y - cy)**2) < light['radius']:
                    return i
            elif 'points' in light:  # Scribble mode
                points = np.array(light['points'])
                dist_to_points = np.sqrt((points[:, 0] - x)**2 + (points[:, 1] - y)**2)
                if np.min(dist_to_points) < 20:  # Click threshold
                    return i
        return None
    
    def add_scribble(self, points):
        """Add a scribble light."""
        self.update_current_color()
        light = {
            'points': points,
            'intensity': self.current_intensity,
            'color': self.current_color.copy(),
            'action': self.current_action,
            'a_norm': self.current_a_norm,
            'b_norm': self.current_b_norm,
            'brush_size': self.slider_radius.val
        }
        self.lights.append(light)
        self.selected_light = len(self.lights) - 1
    
    def delete_light_at(self, x, y):
        idx = self.find_light_at(x, y)
        if idx is not None:
            self.lights.pop(idx)
            if self.selected_light == idx:
                self.selected_light = None
            elif self.selected_light is not None and self.selected_light > idx:
                self.selected_light -= 1
    
    def add_light(self, x, y):
        self.update_current_color()
        light = {
            'center': (x, y),
            'radius': self.slider_radius.val,
            'intensity': self.current_intensity,
            'color': self.current_color.copy(),
            'action': self.current_action,
            'a_norm': self.current_a_norm,
            'b_norm': self.current_b_norm
        }
        self.lights.append(light)
        self.selected_light = len(self.lights) - 1
    
    def select_light(self, idx):
        self.selected_light = idx
        light = self.lights[idx]
        self.slider_intensity.set_val(light['intensity'])
        
        if 'radius' in light:
            self.slider_radius.set_val(light['radius'])
        elif 'brush_size' in light:
            self.slider_radius.set_val(light['brush_size'])
        
        # Update ab marker
        self.current_a_norm = light['a_norm']
        self.current_b_norm = light['b_norm']
        self.current_color = light['color'].copy()
        
        if light['action'] == 'off':
            self.radio_action.set_active(1)
        else:
            self.radio_action.set_active(0)
    
    def on_action_change(self, label):
        self.current_action = 'off' if label == 'Turn OFF' else 'on'
        if self.selected_light is not None:
            self.lights[self.selected_light]['action'] = self.current_action
            self.update_display()
    
    def on_intensity_change(self, val):
        self.current_intensity = val
        if self.selected_light is not None:
            self.lights[self.selected_light]['intensity'] = val
            self.update_display()
    
    def on_radius_change(self, val):
        self.default_radius = val
        if self.selected_light is not None:
            self.lights[self.selected_light]['radius'] = val
            self.update_display()
    
    def on_color_mode_change(self, label):
        self.color_mode = label.lower()
        self.update_current_color()
        if self.selected_light is not None:
            self.lights[self.selected_light]['color'] = self.current_color.copy()
            self.lights[self.selected_light]['a_norm'] = self.current_a_norm
            self.lights[self.selected_light]['b_norm'] = self.current_b_norm
            self.update_display()
    
    def on_temperature_change(self, val):
        self.current_temperature = val
        if self.color_mode == 'temperature':
            self.update_current_color()
            if self.selected_light is not None:
                self.lights[self.selected_light]['color'] = self.current_color.copy()
                self.lights[self.selected_light]['a_norm'] = self.current_a_norm
                self.lights[self.selected_light]['b_norm'] = self.current_b_norm
                self.update_display()
    
    def on_draw_mode_change(self, label):
        """Switch between circle and scribble drawing modes."""
        self.draw_mode = label.lower()
        self.selected_light = None  # Deselect light when switching modes
        self.update_display()
    
    def update_current_color(self):
        if self.color_mode == 'white':
            self.current_color = np.array([1.0, 1.0, 1.0])
            self.current_a_norm = 0.0
            self.current_b_norm = 0.0
        elif self.color_mode == 'temperature':
            self.current_color = kelvin_to_rgb(self.current_temperature)
            # Convert to ab
            lab = rgb_to_lab_normalized(self.current_color)
            self.current_a_norm = lab[1]
            self.current_b_norm = lab[2]
        # ab picker mode keeps current_a_norm, current_b_norm as is
    
    def on_clear(self, event):
        self.lights = []
        self.selected_light = None
        self.update_display()
    
    def on_save(self, event):
        if not self.lights:
            print("No lights to save!")
            self.info_text.set_text("No lights!\nAdd some first.")
            self.fig.canvas.draw_idle()
            return
        
        lightmap = self.create_lightmap()
        
        base = os.path.splitext(os.path.basename(self.image_path))[0]
        idx = 0
        while os.path.exists(f"{base}_lightmap_{idx:04d}.npy"):
            idx += 1
        
        filename = f"{base}_lightmap_{idx:04d}.npy"
        np.save(filename, lightmap)
        print(f"Saved: {filename} | Shape: {lightmap.shape}")
        
        preview = f"{base}_lightmap_{idx:04d}_preview.png"
        self.save_preview(preview)
        print(f"Saved: {preview}")
        
        self.info_text.set_text(f"Saved!\n{filename}\n{preview}")
        self.fig.canvas.draw_idle()
    
    def create_lightmap(self):
        lightmap = np.zeros((self.H, self.W, 4), dtype=np.float32)
        
        for light in self.lights:
            if 'center' in light:  # Circle mode
                cx, cy = light['center']
                radius = light['radius']
                
                # Only process pixels within bounding box
                x_min = max(0, int(cx - radius * 3))
                x_max = min(self.W, int(cx + radius * 3) + 1)
                y_min = max(0, int(cy - radius * 3))
                y_max = min(self.H, int(cy + radius * 3) + 1)
                
                yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
                dist_sq = (xx - cx)**2 + (yy - cy)**2
                sigma = radius / 2.5
                gaussian = np.exp(-dist_sq / (2 * sigma**2))
                mask = gaussian > 0.1
                
                if light['action'] == 'off':
                    lightmap[y_min:y_max, x_min:x_max][mask, 0] = -1.0
                    lightmap[y_min:y_max, x_min:x_max][mask, 1:4] = 0.0
                else:
                    intensity = light['intensity']
                    a_norm = light['a_norm']
                    b_norm = light['b_norm']
                    L_value = intensity * 2.0 - 1.0
                    
                    lightmap[y_min:y_max, x_min:x_max][mask, 0] = 1.0
                    lightmap[y_min:y_max, x_min:x_max][mask, 1] = L_value
                    lightmap[y_min:y_max, x_min:x_max][mask, 2] = a_norm
                    lightmap[y_min:y_max, x_min:x_max][mask, 3] = b_norm
            
            elif 'points' in light:  # Scribble mode
                points = np.array(light['points'], dtype=np.float32)
                brush_size = light['brush_size']
                
                # Draw along scribble path with efficient line rasterization
                for i in range(len(points) - 1):
                    x1, y1 = points[i]
                    x2, y2 = points[i + 1]
                    
                    # Determine bounding box for this segment
                    seg_x_min = max(0, int(min(x1, x2) - brush_size))
                    seg_x_max = min(self.W, int(max(x1, x2) + brush_size) + 1)
                    seg_y_min = max(0, int(min(y1, y2) - brush_size))
                    seg_y_max = min(self.H, int(max(y1, y2) + brush_size) + 1)
                    
                    if seg_x_min >= seg_x_max or seg_y_min >= seg_y_max:
                        continue
                    
                    yy, xx = np.mgrid[seg_y_min:seg_y_max, seg_x_min:seg_x_max]
                    
                    # Distance from point (xx, yy) to line segment
                    dx = x2 - x1
                    dy = y2 - y1
                    length_sq = dx * dx + dy * dy
                    
                    if length_sq < 1e-6:  # Points too close, treat as circle
                        dist_sq = (xx - x1)**2 + (yy - y1)**2
                    else:
                        t = np.clip(((xx - x1) * dx + (yy - y1) * dy) / length_sq, 0, 1)
                        closest_x = x1 + t * dx
                        closest_y = y1 + t * dy
                        dist_sq = (xx - closest_x)**2 + (yy - closest_y)**2
                    
                    mask = dist_sq <= (brush_size / 2.0) ** 2
                    
                    if light['action'] == 'off':
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 0] = -1.0
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 1:4] = 0.0
                    else:
                        intensity = light['intensity']
                        a_norm = light['a_norm']
                        b_norm = light['b_norm']
                        L_value = intensity * 2.0 - 1.0
                        
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 0] = 1.0
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 1] = L_value
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 2] = a_norm
                        lightmap[seg_y_min:seg_y_max, seg_x_min:seg_x_max][mask, 3] = b_norm
        
        return lightmap
    
    def visualize_lightmap(self):
        """
        Visualize the ab channels as RGB with L=100.
        Black background, circles/scribbles show color at L=100.
        """
        lightmap = self.create_lightmap()
        
        # Start with black background
        vis = np.zeros((self.H, self.W, 3), dtype=np.float32)
        
        activation = lightmap[:, :, 0]
        a_norm = lightmap[:, :, 2]
        b_norm = lightmap[:, :, 3]
        
        # For active lights (activation > 0.5), convert ab to RGB with L=100
        mask_on = activation > 0.5
        
        if np.any(mask_on):
            # Use L=100 (L_norm = 1.0) for visualization
            L_norm = np.ones_like(a_norm)
            rgb = lab_normalized_to_rgb(L_norm, a_norm, b_norm)
            vis[mask_on] = rgb[mask_on]
        
        # For turn-off lights, show as dark red
        mask_off = activation < -0.5
        vis[mask_off] = np.array([0.3, 0.0, 0.0], dtype=np.float32)
        
        return np.clip(vis, 0, 1)
    
    def save_preview(self, filename):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(self.base_image)
        for i, light in enumerate(self.lights):
            if 'center' in light:  # Circle
                cx, cy = light['center']
                r = light['radius']
                color = 'red' if light['action'] == 'off' else 'lime'
                circle = Circle((cx, cy), r, fill=False, edgecolor=color, linewidth=2)
                axes[0].add_patch(circle)
                axes[0].text(cx, cy - r - 5, f'L{i}', ha='center', color=color, fontsize=8)
            elif 'points' in light:  # Scribble
                points = np.array(light['points'])
                color = 'red' if light['action'] == 'off' else 'lime'
                axes[0].plot(points[:, 0], points[:, 1], color=color, linewidth=2)
                if len(points) > 0:
                    axes[0].text(points[0, 0], points[0, 1] - 5, f'S{i}', ha='center', color=color, fontsize=8)
        axes[0].set_title('Image with lights')
        axes[0].axis('off')
        
        axes[1].imshow(self.visualize_lightmap())
        axes[1].set_title('Lightmap ab→RGB (L=100)')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def update_display(self):
        # Remove old artists
        for artist in self.light_artists:
            artist.remove()
        self.light_artists = []
        
        # Draw lights on image
        for i, light in enumerate(self.lights):
            if 'center' in light:  # Circle mode
                cx, cy = light['center']
                r = light['radius']
                
                if light['action'] == 'off':
                    color = 'red'
                else:
                    color = 'lime'
                
                lw = 3 if i == self.selected_light else 2
                if i == self.selected_light:
                    color = 'cyan'
                
                circle = Circle((cx, cy), r, fill=False, edgecolor=color, linewidth=lw)
                self.ax_image.add_patch(circle)
                self.light_artists.append(circle)
                
                text = self.ax_image.text(cx, cy - r - 5, f'L{i}', ha='center', 
                                           color=color, fontsize=9, fontweight='bold')
                self.light_artists.append(text)
            
            elif 'points' in light:  # Scribble mode
                points = np.array(light['points'])
                
                if light['action'] == 'off':
                    color = 'red'
                else:
                    color = 'lime'
                
                lw = 3 if i == self.selected_light else 2
                if i == self.selected_light:
                    color = 'cyan'
                
                line, = self.ax_image.plot(points[:, 0], points[:, 1], color=color, linewidth=lw)
                self.light_artists.append(line)
                
                # Label at the start of scribble
                if len(points) > 0:
                    text = self.ax_image.text(points[0, 0], points[0, 1] - 5, f'S{i}', ha='center', 
                                               color=color, fontsize=9, fontweight='bold')
                    self.light_artists.append(text)
        
        # Draw current scribble preview if drawing
        if self.is_drawing and len(self.current_scribble_points) > 1:
            points = np.array(self.current_scribble_points)
            line, = self.ax_image.plot(points[:, 0], points[:, 1], color='yellow', linewidth=2, linestyle='--')
            self.light_artists.append(line)
        
        # Update lightmap preview
        vis = self.visualize_lightmap()
        self.lightmap_display.set_data(vis)
        
        # Update ab marker
        self.ab_marker.set_data([self.current_a_norm], [self.current_b_norm])
        
        # Update color preview
        preview_color = np.ones((10, 10, 3)) * self.current_color
        self.color_preview.set_data(preview_color)
        
        self.update_info()
        self.fig.canvas.draw_idle()
    
    def update_info(self):
        lines = [f"Lights: {len(self.lights)}"]
        
        if self.selected_light is not None:
            light = self.lights[self.selected_light]
            lines.append(f"\nSelected: L{self.selected_light}")
            lines.append(f"  Action: {light['action'].upper()}")
            lines.append(f"  Intensity: {light['intensity']:.2f}")
            lines.append(f"  Radius: {light['radius']:.0f}")
            lines.append(f"  a: {light['a_norm']:.3f}  b: {light['b_norm']:.3f}")
            c = light['color']
            lines.append(f"  RGB: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})")
        else:
            lines.append("\nClick image to add light")
            lines.append("Click ab picker for color")
            lines.append("Right-click to delete")
            lines.append("Scroll to resize")
        
        lines.append("\n────────────────────────")
        lines.append("Lightmap shows ab→RGB (L=100)")
        lines.append("Black = no light")
        lines.append("Dark red = turn OFF")
        
        self.info_text.set_text('\n'.join(lines))
    
    def run(self):
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Interactive Lightmap Editor')
    parser.add_argument('--image', '-i', required=True, help='Path to image (PNG, EXR, CR2, etc.)')
    parser.add_argument('--radius', '-r', type=int, default=60, help='Default light radius')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        return
    
    editor = InteractiveLightmapEditor(args.image, default_radius=args.radius)
    editor.run()


if __name__ == '__main__':
    main()
