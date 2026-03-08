#!/usr/bin/env python3
"""
Creates an animated GIF from 4March.jpg featuring:
- Individual flower sway (each snowdrop sways independently)
- Sparkling particle effects
- "Happy 8 March!" message in light blue at the end
- 10-second loop

Usage:
    python3 create_animation.py [input_image] [output_gif]

Defaults:
    input_image = 4March.jpg  (relative to script directory)
    output_gif  = 8March.gif  (relative to script directory)
"""

import sys
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
import random
import math

SCRIPT_DIR = Path(__file__).parent

# Allow overriding paths via command-line arguments
INPUT_IMAGE = Path(sys.argv[1]) if len(sys.argv) > 1 else SCRIPT_DIR / "4March.jpg"
OUTPUT_GIF  = Path(sys.argv[2]) if len(sys.argv) > 2 else SCRIPT_DIR / "8March.gif"

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --- Configuration ---
FPS = 10
TOTAL_SECONDS = 10
NUM_FRAMES = FPS * TOTAL_SECONDS  # 100 frames
TEXT_APPEAR_FRAME = int(FPS * 7)   # Text starts at 7 seconds
TEXT_FADE_FRAMES = int(FPS * 1.5)  # Text fades in over 1.5 seconds

# Sway parameters
SWAY_AMPLITUDE = 4.0   # max horizontal pixel displacement
SWAY_RADIUS = 80       # influence radius of each flower center

# Spark parameters
MAX_SPARKS_PER_FRAME = 6
SPARK_LIFETIME = int(FPS * 0.6)    # sparks last ~0.6 sec
SPARK_MAX_RADIUS = 4

# Text
MESSAGE = "Happy 8 March!"
TEXT_COLOR = (173, 216, 230)        # light blue

# --- Flower positions (approximate centers of snowdrop stems) ---
# Based on green pixel analysis: flowers are mainly in x=0..290
# These are (x_center, y_bottom) tuples — x is the base of the stem
FLOWER_CENTERS = [
    (30,  280),   # leftmost cluster
    (65,  260),
    (95,  250),
    (125, 240),
    (155, 235),
    (185, 240),
    (215, 245),
    (250, 260),
    (280, 275),
]

# Each flower gets its own random phase and frequency offset
flower_phases = [random.uniform(0, 2 * math.pi) for _ in FLOWER_CENTERS]
flower_freqs  = [random.uniform(0.7, 1.4) for _ in FLOWER_CENTERS]   # Hz
flower_amps   = [random.uniform(0.7, 1.3) * SWAY_AMPLITUDE for _ in FLOWER_CENTERS]


def build_displacement_map(H, W, t):
    """
    Build per-pixel horizontal displacement for a given time t (seconds).
    Each flower sways with its own phase/frequency using a Gaussian
    influence weight so nearby pixels move with it.
    """
    dx = np.zeros((H, W), dtype=np.float32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    for (fx, fy), phase, freq, amp in zip(FLOWER_CENTERS, flower_phases,
                                           flower_freqs, flower_amps):
        # Horizontal distance to flower center
        dist2 = (xx - fx) ** 2 + (yy - fy) ** 2
        weight = np.exp(-dist2 / (2 * SWAY_RADIUS ** 2))

        # Pixels above the flower base sway more; pixels at or below sway less
        # (stems are mostly vertical; top of plant moves more than base)
        # y goes from top(0) to bottom(H-1); fy is near bottom
        height_factor = np.clip((fy - yy) / max(fy, 1), 0, 1)

        sway = amp * math.sin(2 * math.pi * freq * t + phase)
        dx += weight * height_factor * sway

    return dx


def warp_frame(img_arr, t):
    """Return a warped copy of img_arr at time t."""
    H, W = img_arr.shape[:2]
    dx = build_displacement_map(H, W, t)

    # Build coordinate grids
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    src_x = (xx - dx).clip(0, W - 1)
    src_y = yy  # no vertical displacement

    warped = np.zeros_like(img_arr)
    for c in range(3):
        warped[:, :, c] = map_coordinates(
            img_arr[:, :, c],
            [src_y.ravel(), src_x.ravel()],
            order=1,
            mode='nearest'
        ).reshape(H, W)
    return warped


# --- Spark system ---
class Spark:
    def __init__(self, H, W):
        # Sparks appear mainly in the flower area
        self.x = random.uniform(10, 310)
        self.y = random.uniform(30, H - 20)
        self.life = 0
        self.max_life = random.randint(int(SPARK_LIFETIME * 0.5),
                                       SPARK_LIFETIME)
        self.radius_max = random.uniform(1, SPARK_MAX_RADIUS)
        # Color: white/yellow/light gold sparks
        self.color = random.choice([
            (255, 255, 220),
            (255, 255, 180),
            (255, 230, 150),
            (255, 255, 255),
        ])
        self.vx = random.uniform(-1.0, 1.0)
        self.vy = random.uniform(-2.0, -0.3)  # drift upward

    def advance(self):
        self.life += 1
        self.x += self.vx
        self.y += self.vy

    def alive(self):
        return self.life < self.max_life

    def draw(self, draw):
        alpha = 1 - self.life / self.max_life
        r = int(self.radius_max * alpha)
        if r < 1:
            r = 1
        # Draw a bright circle
        x0, y0 = int(self.x) - r, int(self.y) - r
        x1, y1 = int(self.x) + r, int(self.y) + r
        # Interpolate towards white as spark fades
        c = tuple(int(v * alpha + 255 * (1 - alpha)) for v in self.color)
        draw.ellipse([x0, y0, x1, y1], fill=c[:3])

        # Draw a small 4-point star gleam on fresh sparks
        if self.life < 3:
            arm = r * 3
            draw.line([int(self.x) - arm, int(self.y),
                       int(self.x) + arm, int(self.y)],
                      fill=c[:3], width=1)
            draw.line([int(self.x), int(self.y) - arm,
                       int(self.x), int(self.y) + arm],
                      fill=c[:3], width=1)


def add_text_overlay(img, alpha_fraction):
    """
    Draw "Happy 8 March!" in light blue with the given alpha (0..1).
    Returns a new PIL Image.
    """
    W, H = img.size
    overlay = img.copy().convert("RGBA")
    txt_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(txt_layer)

    # Try to use a reasonably sized font; search common cross-platform locations
    font_size = max(28, H // 9)
    FONT_CANDIDATES = [
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        # macOS
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        # Windows
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/Arial.ttf",
    ]
    font = None
    for candidate in FONT_CANDIDATES:
        if os.path.exists(candidate):
            try:
                font = ImageFont.truetype(candidate, font_size)
                break
            except OSError:
                continue
    if font is None:
        font = ImageFont.load_default()

    # Measure text
    bbox = draw.textbbox((0, 0), MESSAGE, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (W - tw) // 2
    ty = H - th - 20  # near the bottom

    # Shadow for readability
    shadow_alpha = int(180 * alpha_fraction)
    draw.text((tx + 2, ty + 2), MESSAGE, font=font,
              fill=(0, 0, 0, shadow_alpha))

    text_alpha = int(255 * alpha_fraction)
    r, g, b = TEXT_COLOR
    draw.text((tx, ty), MESSAGE, font=font, fill=(r, g, b, text_alpha))

    overlay = Image.alpha_composite(overlay, txt_layer)
    return overlay.convert("RGB")


# --- Main animation loop ---
def create_animation():
    print("Loading source image...")
    src = Image.open(INPUT_IMAGE).convert("RGB")
    img_arr = np.array(src)
    H, W = img_arr.shape[:2]
    print(f"Image size: {W}x{H}")

    frames = []
    sparks = []

    print(f"Generating {NUM_FRAMES} frames...")
    for fi in range(NUM_FRAMES):
        t = fi / FPS  # time in seconds

        # --- Warp the image for flower sway ---
        warped = warp_frame(img_arr, t)
        frame_img = Image.fromarray(warped.astype(np.uint8))

        # --- Draw sparks ---
        draw = ImageDraw.Draw(frame_img)

        # Spawn new sparks randomly
        if len(sparks) < MAX_SPARKS_PER_FRAME * 3:
            for _ in range(random.randint(0, 2)):
                sparks.append(Spark(H, W))

        for spark in sparks:
            spark.draw(draw)
            spark.advance()
        sparks = [s for s in sparks if s.alive()]

        # --- Text overlay for last portion ---
        if fi >= TEXT_APPEAR_FRAME:
            elapsed = fi - TEXT_APPEAR_FRAME
            alpha = min(1.0, elapsed / TEXT_FADE_FRAMES)
            frame_img = add_text_overlay(frame_img, alpha)

        frames.append(frame_img)

        if (fi + 1) % 30 == 0:
            print(f"  Frame {fi + 1}/{NUM_FRAMES} done")

    # --- Save as GIF ---
    out_path = OUTPUT_GIF
    print(f"Saving GIF to {out_path} ...")
    # Convert frames to palette mode for smaller file size
    duration_ms = 100  # 100ms = 10 centiseconds → exactly 10fps

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        loop=0,               # 0 = loop forever
        duration=duration_ms,
        optimize=False,
    )
    print(f"Done! GIF saved: {out_path}")
    print(f"Total frames: {NUM_FRAMES}, FPS: {FPS}, Duration: {TOTAL_SECONDS}s")


if __name__ == "__main__":
    create_animation()
