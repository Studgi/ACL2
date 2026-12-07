# src/pipeline/mascot.py
"""
Custom mascot "Trio" asset preparation, pixel-perfect GIF animation
(beak-opening talk + blinking breathing idle), Krita-editable PNG
Survey Corps cape overlay, and Mistral-style pixel-grid computer scene hero.

Krita editing workflow (all files in `f1-graph-rag/assets/`):
  - `trio_clean.png`  : 49x48 transparent base sprite (Layer 1 reference in Krita)
  - `trio_cloak.png`  : 49x48 transparent cape-only overlay (edit in Krita & save!)
  - `trio_talk.png`   : 49x48 beak-open talking frame (auto-rebuilds `trio_talk.gif`)
  - `trio_blink.png`  : 49x48 eyes-closed blink frame (auto-rebuilds `trio_idle.gif`)

All image operations use lossless nearest-neighbor pixel operations (zero blur).
All emitted HTML strings are stripped of leading indentation per line so
Streamlit's Markdown parser never treats them as indented code blocks.
"""
from __future__ import annotations

import base64
from collections import deque
from datetime import datetime
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw


def clean_html(markup: str) -> str:
    """Strip leading whitespace from every line so CommonMark never creates a code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def _is_near_white_opaque(rgba: Tuple[int, int, int, int], threshold: int = 242) -> bool:
    r, g, b, a = rgba
    return a > 200 and r >= threshold and g >= threshold and b >= threshold


def _flood_fill_exterior_white(img: Image.Image) -> Image.Image:
    """Flood-fill only exterior connected white background pixels to transparent."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()

    seeds: List[Tuple[int, int]] = []
    for x in range(w):
        if _is_near_white_opaque(px[x, 0]):
            seeds.append((x, 0))
        if _is_near_white_opaque(px[x, h - 1]):
            seeds.append((x, h - 1))
    for y in range(h):
        if _is_near_white_opaque(px[0, y]):
            seeds.append((0, y))
        if _is_near_white_opaque(px[w - 1, y]):
            seeds.append((w - 1, y))

    if not seeds:
        return rgba

    visited = set(seeds)
    q = deque(seeds)
    while q:
        cx, cy = q.popleft()
        px[cx, cy] = (0, 0, 0, 0)
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in visited:
                if _is_near_white_opaque(px[nx, ny]):
                    visited.add((nx, ny))
                    q.append((nx, ny))
    return rgba


def _remove_stray_specks(img: Image.Image, max_speck_pixels: int = 3) -> Image.Image:
    """Remove tiny disconnected stray specks (<= max_speck_pixels) in empty corners."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    visited = [[False] * w for _ in range(h)]
    components: List[List[Tuple[int, int]]] = []

    for y in range(h):
        for x in range(w):
            if visited[y][x] or px[x, y][3] < 20:
                continue
            comp: List[Tuple[int, int]] = []
            q = deque([(x, y)])
            visited[y][x] = True
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx] and px[nx, ny][3] >= 20:
                            visited[ny][nx] = True
                            q.append((nx, ny))
            components.append(comp)

    if len(components) <= 1:
        return rgba

    largest = max(len(c) for c in components)
    for comp in components:
        if len(comp) <= max_speck_pixels and len(comp) < largest:
            for cx, cy in comp:
                px[cx, cy] = (0, 0, 0, 0)
    return rgba


def _tight_crop_with_padding(img: Image.Image, pad: int = 1) -> Image.Image:
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba
    cropped = rgba.crop(bbox)
    cw, ch = cropped.size
    out = Image.new("RGBA", (cw + 2 * pad, ch + 2 * pad), (0, 0, 0, 0))
    out.paste(cropped, (pad, pad))
    return out


def _rgba_to_gif_frame(frame: Image.Image) -> Image.Image:
    """Quantize an RGBA pixel-art frame losslessly to a 256-color palette with transparent index 255."""
    rgba = frame.convert("RGBA")
    alpha = rgba.getchannel("A")
    rgb = rgba.convert("RGB")
    pal_img = rgb.quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    pal_px = pal_img.load()
    a_px = alpha.load()
    w, h = rgba.size
    for y in range(h):
        for x in range(w):
            if a_px[x, y] < 20:
                pal_px[x, y] = 255
    pal_img.info["transparency"] = 255
    return pal_img


GIF_PIXEL_SCALE = 5


def _save_pixel_gif(
    frames: List[Image.Image],
    out_path: Path,
    durations_ms: List[int],
    scale: int = GIF_PIXEL_SCALE,
) -> None:
    """Save crisp pixel-art RGBA frames as a transparent looping GIF upscaled `scale`x nearest-neighbor."""
    scaled = [
        f.convert("RGBA").resize((f.width * scale, f.height * scale), Image.Resampling.NEAREST)
        if scale > 1
        else f.convert("RGBA")
        for f in frames
    ]
    p_frames = [_rgba_to_gif_frame(f) for f in scaled]
    p_frames[0].save(
        out_path,
        save_all=True,
        append_images=p_frames[1:],
        duration=durations_ms,
        loop=0,
        disposal=2,
        transparency=255,
        optimize=False,
    )


def _make_blink_frame(clean_img: Image.Image) -> Image.Image:
    """Close Trio's exact eye pixels (x=11..12, y=14..15) into a crisp eyelid blink."""
    out = clean_img.copy().convert("RGBA")
    w, h = out.size
    if w >= 49 and h >= 48:
        px = out.load()
        px[11, 14] = (158, 156, 154, 255)
        px[12, 14] = (158, 156, 154, 255)
        px[10, 15] = (92, 92, 92, 255)
        px[11, 15] = (24, 24, 24, 255)
        px[12, 15] = (24, 24, 24, 255)
        px[13, 15] = (92, 92, 92, 255)
    return out


def _make_beak_talk_frame(clean_img: Image.Image) -> Image.Image:
    """Open Trio's lower beak mandible cleanly while keeping head, eye, fez, body, and feet steady."""
    out = clean_img.copy().convert("RGBA")
    w, h = out.size
    if w >= 49 and h >= 48:
        px = out.load()
        px[2, 20] = (127, 124, 124, 255)
        px[3, 20] = (69, 70, 74, 255)
        px[4, 20] = (33, 33, 35, 255)
        px[3, 21] = (30, 26, 26, 255)
        px[4, 21] = (146, 56, 52, 255)
        px[5, 21] = (176, 74, 58, 255)
        px[6, 21] = (46, 36, 36, 255)
        px[2, 21] = (0, 0, 0, 0)
        px[3, 22] = (118, 46, 44, 255)
        px[4, 22] = (42, 42, 45, 255)
        px[5, 22] = (68, 69, 73, 255)
        px[6, 22] = (38, 38, 41, 255)
        px[3, 23] = (28, 28, 30, 255)
        px[4, 23] = (54, 54, 58, 255)
        px[5, 23] = (32, 32, 34, 255)
        px[4, 24] = (24, 24, 24, 255)
        px[5, 24] = (72, 70, 68, 255)
    return out


def _make_breathe_frame(clean_img: Image.Image) -> Image.Image:
    """Subtle 1px breathing lift while Trio's claws stay firmly planted on the hairline."""
    w, h = clean_img.size
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    feet_y = max(1, h - 7)
    upper = clean_img.crop((0, 0, w, feet_y))
    lower = clean_img.crop((0, feet_y, w, h))
    out.paste(lower, (0, feet_y), lower)
    out.paste(upper, (0, -1), upper)
    seam = clean_img.crop((0, feet_y - 1, w, feet_y + 1))
    out.paste(seam, (0, feet_y - 1), seam)
    return out


# ---------------------------------------------------------------------------
# Flowing Survey Corps Cape (Attack on Titan Scout Regiment) on 49x48 grid:
# - Gathered hood/collar wrapping around Trio's nape (x=15..22, y=15..19)
# - Silver/steel clasp at front throat (x=13..15, y=19..21)
# - Sweeping, flared cape billowing outward past the back/wing (x=14..45, y=18..34)
#   with pleated folds and a fluttering notched hem + crisp Wings of Freedom crest!
# ---------------------------------------------------------------------------
_CAPE_ROWS: List[Tuple[int, int, int]] = [
    # (y, x_start, x_end inclusive) — outer silhouette of hood collar + billowing cape
    (15, 17, 21),
    (16, 16, 23),
    (17, 15, 26),
    (18, 14, 29),
    (19, 13, 33),
    (20, 12, 36),
    (21, 13, 39),
    (22, 14, 42),
    (23, 15, 44),
    (24, 15, 45),
    (25, 16, 46),
    (26, 17, 46),
    (27, 18, 45),
    (28, 19, 44),
    (29, 20, 42),
    (30, 22, 39),
    (31, 24, 34),
]


def _make_default_cloak_png(size: Tuple[int, int]) -> Image.Image:
    """
    Generate a clean, billowing Attack on Titan Survey Corps cape (49x48 transparent PNG)
    with a gathered hood collar, chest clasp, flowing pleated cape silhouette, and crisp
    Wings of Freedom back crest. Users can open & edit `assets/trio_cloak.png` in Krita!
    """
    w, h = size
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = im.load()

    INK = (24, 24, 24, 255)
    GREEN_LIGHT = (62, 114, 78, 255)    # sunlit shoulder highlight
    GREEN_MID = (45, 90, 61, 255)       # classic Survey Corps forest green
    GREEN_DARK = (29, 62, 42, 255)      # deep cape pleat shadow
    CLASP_LIGHT = (232, 232, 226, 255)  # silver neck clasp
    CLASP_STEEL = (94, 114, 145, 255)   # steel blue accent
    CREST_WHITE = (247, 247, 245, 255)  # Wings of Freedom white wing

    # 1. Fill interior silhouette mask
    mask = set()
    for y, x0, x1 in _CAPE_ROWS:
        if 0 <= y < h:
            for x in range(max(0, x0), min(w, x1 + 1)):
                mask.add((x, y))

    # Notched billowing hem cutouts at bottom edge for natural cloth flutter
    for cut in ((31, 30), (32, 30), (36, 29), (37, 29), (41, 28), (43, 27)):
        mask.discard(cut)

    # 2. Paint base forest green + shading pleats
    for x, y in mask:
        # Highlight along upper collar & top flowing ridge
        if y <= 19 or (y <= 22 and x >= 24 and x <= 37):
            px[x, y] = GREEN_LIGHT
        else:
            px[x, y] = GREEN_MID

        # Flowing diagonal cloth pleats sweeping toward the trailing edge
        diag = (x - y)
        if diag in (6, 7, 14, 15) and y >= 21:
            px[x, y] = GREEN_DARK
        # Deep underside hem shadow
        if (x, y + 1) not in mask or (x, y + 2) not in mask:
            px[x, y] = GREEN_DARK
        # Collar hood gather shadow right behind nape
        if 16 <= x <= 21 and y in (17, 18):
            px[x, y] = GREEN_DARK

    # 3. Crisp 1px ink outline on every perimeter pixel of the cape
    for x, y in list(mask):
        is_edge = any((x + dx, y + dy) not in mask for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        if is_edge:
            px[x, y] = INK

    # 4. Neck clasp at front throat (x=14..15, y=19..20)
    for cx, cy, col in (
        (14, 19, CLASP_LIGHT),
        (15, 19, CLASP_STEEL),
        (14, 20, CLASP_STEEL),
        (15, 20, CLASP_LIGHT),
    ):
        if (cx, cy) in mask:
            px[cx, cy] = col

    # 5. Crisp pixel Wings of Freedom crest centered on the cape back (x=24..31, y=22..27)
    crest_pixels = [
        # Dark shield backdrop
        (25, 22, INK), (26, 22, INK), (27, 22, INK), (28, 22, INK), (29, 22, INK),
        (25, 23, INK), (29, 23, INK), (26, 27, INK), (27, 27, INK), (28, 27, INK),
        # Left steel-blue wing
        (24, 22, CLASP_STEEL), (24, 23, CLASP_STEEL), (25, 23, CLASP_STEEL),
        (25, 24, CLASP_STEEL), (26, 24, CLASP_STEEL), (26, 25, CLASP_STEEL),
        (27, 26, CLASP_STEEL),
        # Right white wing overlapping in front
        (30, 22, CREST_WHITE), (29, 23, CREST_WHITE), (30, 23, CREST_WHITE),
        (28, 24, CREST_WHITE), (29, 24, CREST_WHITE), (27, 25, CREST_WHITE),
        (28, 25, CREST_WHITE), (27, 26, CREST_WHITE),
    ]
    for cx, cy, col in crest_pixels:
        if 0 <= cx < w and 0 <= cy < h:
            px[cx, cy] = col

    return im


def _resize_if_needed(img: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
    if img.size == target_size:
        return img
    return img.resize(target_size, Image.Resampling.NEAREST)


def _make_blush_frame(clean_img: Image.Image) -> Image.Image:
    """
    Create an expressive blushing Trio frame (49x48) with rosy pixel cheeks
    right beneath Trio's eye plus a tiny white eye-sparkle highlight.
    Krita-editable via `assets/trio_blush.png`.
    """
    im = clean_img.copy().convert("RGBA")
    px = im.load()
    w, h = im.size

    ROSY_CORE = (228, 96, 118, 255)
    ROSY_SOFT = (240, 146, 160, 255)
    EYE_GLINT = (247, 247, 245, 255)

    for bx, by in ((11, 18), (12, 18), (13, 18), (14, 18)):
        if 0 <= bx < w and 0 <= by < h and px[bx, by][3] > 0:
            px[bx, by] = ROSY_CORE
    for bx, by in ((10, 18), (11, 17), (12, 17), (13, 17), (14, 17), (15, 18), (11, 19), (12, 19), (13, 19), (14, 19)):
        if 0 <= bx < w and 0 <= by < h and px[bx, by][3] > 0:
            px[bx, by] = ROSY_SOFT

    if 11 < w and 14 < h:
        px[11, 14] = EYE_GLINT
    return im


def _make_tail_wag_frame(clean_img: Image.Image) -> Image.Image:
    """
    Create a lively expressive idle frame where Trio's red tail tip (x>=34, y>=34)
    gives a subtle 1px upward wag while keeping feet firmly planted.
    """
    im = clean_img.copy().convert("RGBA")
    w, h = im.size
    src = clean_img.convert("RGBA").load()
    dst = im.load()
    for x in range(34, w):
        for y in range(34, h):
            dst[x, y] = (0, 0, 0, 0)
    for x in range(34, w):
        for y in range(34, h):
            r, g, b, a = src[x, y]
            if a == 0:
                continue
            ny = max(33, y - 1)
            dst[x, ny] = (r, g, b, a)
    return im


def _make_wavy_cloak_frames(cloak_img: Image.Image) -> List[Image.Image]:
    """
    Create a 4-frame crisp pixel-art wind-ripple animation from ANY 49x48
    trio_cloak.png (including custom Krita edits!). Anchors the neck/collar
    (x <= 24) to Trio while sending a traveling wave down the trailing hem.
    """
    rgba = cloak_img.convert("RGBA")
    w, h = rgba.size
    src = rgba.load()

    phases = [
        (0, 0, 0),
        (0, -1, -1),
        (-1, 0, 1),
        (0, 1, 0),
    ]
    frames: List[Image.Image] = []
    for mid_dy, tail_dy, far_dy in phases:
        frame = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dst = frame.load()
        for x in range(w):
            if x <= 24:
                dy = 0
            elif x <= 32:
                dy = mid_dy
            elif x <= 40:
                dy = tail_dy
            else:
                dy = far_dy
            for y in range(h):
                r, g, b, a = src[x, y]
                if a == 0:
                    continue
                ny = y + dy
                if 0 <= ny < h:
                    dst[x, ny] = (r, g, b, a)
        frames.append(frame)
    return frames


def ensure_trio_assets(assets_dir: Path, force_rebuild: bool = False) -> Dict[str, Optional[Path]]:
    """
    Ensure Trio's PNGs and animated GIFs exist in `assets_dir`.
    User edits in Krita to `trio_cloak.png`, `trio_talk.png`, or `trio_blink.png`
    are NEVER overwritten (unless `force_rebuild=True`) and automatically trigger
    rebuilding `trio_idle.gif` / `trio_talk.gif`.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    source = assets_dir / "trio.png"
    if not source.exists():
        alt = assets_dir / "conure_mascot.png"
        source = alt if alt.exists() else source

    clean_path = assets_dir / "trio_clean.png"
    blink_path = assets_dir / "trio_blink.png"
    talk_png_path = assets_dir / "trio_talk.png"
    blush_png_path = assets_dir / "trio_blush.png"
    cloak_png_path = assets_dir / "trio_cloak.png"
    idle_path = assets_dir / "trio_idle.gif"
    talk_gif_path = assets_dir / "trio_talk.gif"
    blush_gif_path = assets_dir / "trio_blush.gif"

    if not source.exists():
        return {
            "source": None, "clean": None, "blink": None,
            "talk_png": None, "blush_png": None, "cloak": None,
            "cloak_gif": None, "idle": None, "talk": None, "blush": None,
        }

    src_mtime = source.stat().st_mtime
    needs_clean = force_rebuild or (not clean_path.exists()) or (clean_path.stat().st_mtime < src_mtime)

    if needs_clean:
        raw = Image.open(source).convert("RGBA")
        cleaned = _flood_fill_exterior_white(raw)
        cleaned = _remove_stray_specks(cleaned, max_speck_pixels=3)
        cleaned = _tight_crop_with_padding(cleaned, pad=1)
        cleaned.save(clean_path, format="PNG")
    else:
        cleaned = Image.open(clean_path).convert("RGBA")

    if force_rebuild or not blink_path.exists():
        _make_blink_frame(cleaned).save(blink_path, format="PNG")
    if force_rebuild or not talk_png_path.exists():
        _make_beak_talk_frame(cleaned).save(talk_png_path, format="PNG")
    if force_rebuild or not blush_png_path.exists():
        _make_blush_frame(cleaned).save(blush_png_path, format="PNG")
    if force_rebuild or not cloak_png_path.exists():
        _make_default_cloak_png(cleaned.size).save(cloak_png_path, format="PNG")

    blink_img = _resize_if_needed(Image.open(blink_path).convert("RGBA"), cleaned.size)
    talk_img = _resize_if_needed(Image.open(talk_png_path).convert("RGBA"), cleaned.size)
    blush_img = _resize_if_needed(Image.open(blush_png_path).convert("RGBA"), cleaned.size)
    cloak_img = _resize_if_needed(Image.open(cloak_png_path).convert("RGBA"), cleaned.size)
    cloak_gif_path = assets_dir / "trio_cloak.gif"

    idle_deps_mtime = max(clean_path.stat().st_mtime, blink_path.stat().st_mtime)
    talk_deps_mtime = max(clean_path.stat().st_mtime, talk_png_path.stat().st_mtime, blink_path.stat().st_mtime)
    blush_deps_mtime = max(clean_path.stat().st_mtime, blush_png_path.stat().st_mtime, blink_path.stat().st_mtime)
    cloak_deps_mtime = cloak_png_path.stat().st_mtime

    if force_rebuild or (not idle_path.exists()) or (idle_path.stat().st_mtime < idle_deps_mtime):
        breathe = _make_breathe_frame(cleaned)
        wag = _make_tail_wag_frame(cleaned)
        idle_frames = [cleaned, breathe, wag, cleaned, blink_img, cleaned, breathe, blink_img, wag, cleaned]
        idle_durations = [760, 620, 260, 620, 145, 780, 620, 140, 260, 480]
        _save_pixel_gif(idle_frames, idle_path, idle_durations)

    if force_rebuild or (not talk_gif_path.exists()) or (talk_gif_path.stat().st_mtime < talk_deps_mtime):
        talk_frames = [cleaned, talk_img, cleaned, talk_img, blink_img, talk_img]
        talk_durations = [210, 180, 160, 210, 140, 190]
        _save_pixel_gif(talk_frames, talk_gif_path, talk_durations)

    if force_rebuild or (not blush_gif_path.exists()) or (blush_gif_path.stat().st_mtime < blush_deps_mtime):
        blush_breathe = _make_breathe_frame(blush_img)
        blush_blink = _make_blush_frame(blink_img)
        blush_frames = [blush_img, blush_breathe, blush_img, blush_blink, blush_img, blush_breathe]
        blush_durations = [620, 520, 560, 160, 640, 520]
        _save_pixel_gif(blush_frames, blush_gif_path, blush_durations)

    if force_rebuild or (not cloak_gif_path.exists()) or (cloak_gif_path.stat().st_mtime < cloak_deps_mtime):
        wavy_frames = _make_wavy_cloak_frames(cloak_img)
        _save_pixel_gif(wavy_frames, cloak_gif_path, [180, 160, 170, 170])

    return {
        "source": source,
        "clean": clean_path,
        "blink": blink_path,
        "talk_png": talk_png_path,
        "blush_png": blush_png_path,
        "cloak": cloak_png_path,
        "cloak_gif": cloak_gif_path,
        "idle": idle_path,
        "talk": talk_gif_path,
        "blush": blush_gif_path,
    }


def is_scout_watch_night(now: Optional[datetime] = None) -> bool:
    """Return True during night watch hours (>= 18:00 or < 06:00 local time)."""
    dt = now or datetime.now()
    return dt.hour >= 18 or dt.hour < 6


# ---------------------------------------------------------------------------
# Crisp Pixel-Art SVGs (Zero-Indentation Safe for Streamlit Markdown)
# ---------------------------------------------------------------------------

WINGS_OF_FREEDOM_WATERMARK_SVG = clean_html("""
<svg class="trio-wings-bg" viewBox="0 0 32 32" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect x="7" y="4" width="18" height="2" fill="#181818"/>
<rect x="6" y="6" width="20" height="12" fill="#181818" opacity="0.22"/>
<rect x="8" y="18" width="16" height="4" fill="#181818" opacity="0.22"/>
<rect x="10" y="22" width="12" height="3" fill="#181818" opacity="0.22"/>
<rect x="13" y="25" width="6" height="3" fill="#181818" opacity="0.22"/>
<rect x="3" y="6" width="5" height="2" fill="#5E7291"/>
<rect x="4" y="8" width="6" height="2" fill="#5E7291"/>
<rect x="6" y="10" width="7" height="2" fill="#5E7291"/>
<rect x="8" y="12" width="7" height="2" fill="#5E7291"/>
<rect x="10" y="14" width="6" height="2" fill="#5E7291"/>
<rect x="12" y="16" width="5" height="3" fill="#5E7291"/>
<rect x="14" y="19" width="4" height="4" fill="#5E7291"/>
<rect x="24" y="6" width="5" height="2" fill="#181818"/>
<rect x="22" y="8" width="6" height="2" fill="#181818"/>
<rect x="19" y="10" width="7" height="2" fill="#181818"/>
<rect x="17" y="12" width="7" height="2" fill="#181818"/>
<rect x="16" y="14" width="6" height="2" fill="#181818"/>
<rect x="15" y="16" width="5" height="3" fill="#181818"/>
<rect x="14" y="19" width="4" height="4" fill="#181818"/>
<rect x="15" y="11" width="2" height="12" fill="#181818"/>
</svg>
""")

# Retro Mistral-inspired pixel desktop computer monitor — DAYLIGHT palette
PIXEL_COMPUTER_DAY_SVG = clean_html("""
<svg class="hero-computer-svg" width="170" height="152" viewBox="0 0 39 35" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-label="Daylight retro telemetry terminal">
<rect x="2" y="2" width="35" height="23" fill="#FFFFFF"/>
<rect x="2" y="2" width="35" height="1" fill="#D6D6D0"/>
<rect x="36" y="2" width="1" height="23" fill="#D6D6D0"/>
<rect x="2" y="24" width="35" height="1" fill="#C8C8C0"/>
<rect x="4" y="4" width="31" height="18" fill="#EEEEEC"/>
<rect x="4" y="4" width="31" height="1" fill="#D6D6D0"/>
<rect x="4" y="4" width="1" height="18" fill="#D6D6D0"/>
<rect x="17" y="7" width="5" height="1" fill="#181818"/>
<rect x="15" y="8" width="9" height="1" fill="#181818"/>
<rect x="14" y="9" width="11" height="5" fill="#181818"/>
<rect x="15" y="14" width="9" height="1" fill="#181818"/>
<rect x="17" y="15" width="5" height="1" fill="#181818"/>
<rect x="18" y="10" width="3" height="3" fill="#EEEEEC"/>
<rect x="19" y="8" width="1" height="2" fill="#EEEEEC"/>
<rect x="19" y="13" width="1" height="2" fill="#EEEEEC"/>
<rect x="15" y="11" width="3" height="1" fill="#EEEEEC"/>
<rect x="21" y="11" width="3" height="1" fill="#EEEEEC"/>
<rect x="7" y="18" width="8" height="1" fill="#C43C2E"/>
<rect x="16" y="18" width="6" height="1" fill="#5E7291"/>
<rect x="23" y="18" width="9" height="1" fill="#181818"/>
<rect x="33" y="23" width="1" height="1" fill="#C43C2E"/>
<rect x="14" y="25" width="7" height="3" fill="#D6D6D0"/>
<rect x="16" y="25" width="5" height="3" fill="#E6E6E2"/>
<rect x="11" y="28" width="11" height="3" fill="#E6E6E2"/>
<rect x="11" y="28" width="3" height="3" fill="#D6D6D0"/>
<rect x="7" y="31" width="21" height="3" fill="#EFEFED"/>
<rect x="7" y="33" width="21" height="1" fill="#D6D6D0"/>
</svg>
""")

# Retro Mistral-inspired pixel desktop computer monitor — NIGHT palette (dark chassis + glowing CRT!)
PIXEL_COMPUTER_NIGHT_SVG = clean_html("""
<svg class="hero-computer-svg" width="170" height="152" viewBox="0 0 39 35" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-label="Night retro telemetry terminal">
<rect x="2" y="2" width="35" height="23" fill="#2A2F3D"/>
<rect x="2" y="2" width="35" height="1" fill="#3B4254"/>
<rect x="36" y="2" width="1" height="23" fill="#181C26"/>
<rect x="2" y="24" width="35" height="1" fill="#141720"/>
<rect x="4" y="4" width="31" height="18" fill="#10131C"/>
<rect x="4" y="4" width="31" height="1" fill="#0B0D14"/>
<rect x="4" y="4" width="1" height="18" fill="#0B0D14"/>
<rect x="14" y="7" width="4" height="2" fill="#5E7291"/>
<rect x="15" y="9" width="4" height="2" fill="#5E7291"/>
<rect x="16" y="11" width="3" height="3" fill="#5E7291"/>
<rect x="21" y="7" width="4" height="2" fill="#F7F7F5"/>
<rect x="20" y="9" width="4" height="2" fill="#F7F7F5"/>
<rect x="20" y="11" width="3" height="3" fill="#F7F7F5"/>
<rect x="18" y="14" width="3" height="2" fill="#3E7A54"/>
<rect x="8" y="18" width="7" height="1" fill="#3E7A54"/>
<rect x="17" y="18" width="14" height="1" fill="#E8C56B"/>
<rect x="33" y="23" width="1" height="1" fill="#3E7A54"/>
<rect x="14" y="25" width="7" height="3" fill="#1D212C"/>
<rect x="16" y="25" width="5" height="3" fill="#262B38"/>
<rect x="11" y="28" width="11" height="3" fill="#262B38"/>
<rect x="11" y="28" width="3" height="3" fill="#1B1F29"/>
<rect x="7" y="31" width="21" height="3" fill="#2A2F3D"/>
<rect x="7" y="33" width="21" height="1" fill="#141720"/>
</svg>
""")

PIXEL_COMPUTER_SVG = PIXEL_COMPUTER_DAY_SVG

# Pixel-art MORNING city skyline backdrop
MORNING_CITY_BG_SVG = clean_html("""
<svg class="city-bg-svg" viewBox="0 0 160 72" preserveAspectRatio="xMidYMax slice" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect x="0" y="0" width="160" height="24" fill="#EFECE2"/>
<rect x="0" y="24" width="160" height="24" fill="#F4F2EA"/>
<rect x="0" y="48" width="160" height="24" fill="#F7F6F0"/>
<rect x="18" y="8" width="8" height="8" fill="#E8C56B"/>
<rect x="20" y="6" width="4" height="12" fill="#E8C56B"/>
<rect x="16" y="10" width="12" height="4" fill="#E8C56B"/>
<rect x="44" y="11" width="16" height="3" fill="#FFFFFF"/>
<rect x="47" y="9" width="9" height="2" fill="#FFFFFF"/>
<rect x="108" y="9" width="20" height="3" fill="#FFFFFF"/>
<rect x="112" y="7" width="11" height="2" fill="#FFFFFF"/>
<rect x="0" y="40" width="16" height="32" fill="#E2DFD4"/>
<rect x="18" y="34" width="14" height="38" fill="#E2DFD4"/>
<rect x="34" y="44" width="18" height="28" fill="#E2DFD4"/>
<rect x="54" y="30" width="14" height="42" fill="#E2DFD4"/>
<rect x="60" y="24" width="2" height="6" fill="#D3CFC2"/>
<rect x="70" y="42" width="18" height="30" fill="#E2DFD4"/>
<rect x="90" y="32" width="16" height="40" fill="#E2DFD4"/>
<rect x="108" y="38" width="16" height="34" fill="#E2DFD4"/>
<rect x="126" y="28" width="14" height="44" fill="#E2DFD4"/>
<rect x="142" y="36" width="18" height="36" fill="#E2DFD4"/>
<rect x="4" y="48" width="14" height="24" fill="#D4D0C4"/>
<rect x="24" y="42" width="16" height="30" fill="#CFCBBF"/>
<rect x="44" y="50" width="14" height="22" fill="#D4D0C4"/>
<rect x="98" y="46" width="16" height="26" fill="#CFCBBF"/>
<rect x="118" y="40" width="18" height="32" fill="#D4D0C4"/>
<rect x="140" y="46" width="16" height="26" fill="#CFCBBF"/>
<rect x="7" y="51" width="2" height="2" fill="#F7F7F5"/><rect x="12" y="51" width="2" height="2" fill="#F7F7F5"/>
<rect x="7" y="56" width="2" height="2" fill="#F7F7F5"/><rect x="12" y="56" width="2" height="2" fill="#F7F7F5"/>
<rect x="27" y="46" width="2" height="2" fill="#F7F7F5"/><rect x="32" y="46" width="2" height="2" fill="#F7F7F5"/><rect x="36" y="46" width="2" height="2" fill="#F7F7F5"/>
<rect x="27" y="52" width="2" height="2" fill="#F7F7F5"/><rect x="32" y="52" width="2" height="2" fill="#F7F7F5"/><rect x="36" y="52" width="2" height="2" fill="#F7F7F5"/>
<rect x="102" y="50" width="2" height="2" fill="#F7F7F5"/><rect x="108" y="50" width="2" height="2" fill="#F7F7F5"/>
<rect x="122" y="45" width="2" height="2" fill="#F7F7F5"/><rect x="127" y="45" width="2" height="2" fill="#F7F7F5"/><rect x="132" y="45" width="2" height="2" fill="#F7F7F5"/>
<rect x="122" y="51" width="2" height="2" fill="#F7F7F5"/><rect x="127" y="51" width="2" height="2" fill="#F7F7F5"/>
<rect x="144" y="50" width="2" height="2" fill="#F7F7F5"/><rect x="150" y="50" width="2" height="2" fill="#F7F7F5"/>
<rect x="0" y="68" width="160" height="4" fill="#C6C2B6"/>
</svg>
""")

# Pixel-art NIGHT city skyline backdrop (matching silhouette + stars + moon + lit windows)
NIGHT_CITY_BG_SVG = clean_html("""
<svg class="city-bg-svg" viewBox="0 0 160 72" preserveAspectRatio="xMidYMax slice" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect x="0" y="0" width="160" height="24" fill="#11131C"/>
<rect x="0" y="24" width="160" height="24" fill="#171B28"/>
<rect x="0" y="48" width="160" height="24" fill="#1D2233"/>
<rect x="134" y="7" width="6" height="8" fill="#E8C56B"/>
<rect x="132" y="9" width="2" height="4" fill="#E8C56B"/>
<rect x="136" y="8" width="4" height="6" fill="#11131C"/>
<rect x="12" y="8" width="1" height="1" fill="#F7F7F5"/>
<rect x="26" y="14" width="2" height="2" fill="#E8C56B"/>
<rect x="42" y="6" width="1" height="1" fill="#F7F7F5"/>
<rect x="64" y="11" width="1" height="1" fill="#B8C4D8"/>
<rect x="88" y="7" width="2" height="2" fill="#F7F7F5"/>
<rect x="104" y="14" width="1" height="1" fill="#E8C56B"/>
<rect x="118" y="6" width="1" height="1" fill="#F7F7F5"/>
<rect x="150" y="16" width="1" height="1" fill="#B8C4D8"/>
<rect x="0" y="40" width="16" height="32" fill="#161A26"/>
<rect x="18" y="34" width="14" height="38" fill="#161A26"/>
<rect x="34" y="44" width="18" height="28" fill="#161A26"/>
<rect x="54" y="30" width="14" height="42" fill="#161A26"/>
<rect x="60" y="24" width="2" height="6" fill="#262D42"/>
<rect x="60" y="23" width="2" height="1" fill="#C43C2E"/>
<rect x="70" y="42" width="18" height="30" fill="#161A26"/>
<rect x="90" y="32" width="16" height="40" fill="#161A26"/>
<rect x="108" y="38" width="16" height="34" fill="#161A26"/>
<rect x="126" y="28" width="14" height="44" fill="#161A26"/>
<rect x="142" y="36" width="18" height="36" fill="#161A26"/>
<rect x="4" y="48" width="14" height="24" fill="#212738"/>
<rect x="24" y="42" width="16" height="30" fill="#262D40"/>
<rect x="44" y="50" width="14" height="22" fill="#212738"/>
<rect x="98" y="46" width="16" height="26" fill="#262D40"/>
<rect x="118" y="40" width="18" height="32" fill="#212738"/>
<rect x="140" y="46" width="16" height="26" fill="#262D40"/>
<rect x="7" y="51" width="2" height="2" fill="#E8C56B"/><rect x="12" y="56" width="2" height="2" fill="#5E7291"/>
<rect x="27" y="46" width="2" height="2" fill="#E8C56B"/><rect x="36" y="46" width="2" height="2" fill="#E8C56B"/>
<rect x="32" y="52" width="2" height="2" fill="#5E7291"/><rect x="27" y="58" width="2" height="2" fill="#E8C56B"/>
<rect x="48" y="54" width="2" height="2" fill="#E8C56B"/><rect x="52" y="59" width="2" height="2" fill="#5E7291"/>
<rect x="102" y="50" width="2" height="2" fill="#E8C56B"/><rect x="108" y="56" width="2" height="2" fill="#E8C56B"/>
<rect x="122" y="45" width="2" height="2" fill="#5E7291"/><rect x="127" y="45" width="2" height="2" fill="#E8C56B"/><rect x="132" y="51" width="2" height="2" fill="#E8C56B"/>
<rect x="122" y="56" width="2" height="2" fill="#E8C56B"/><rect x="144" y="50" width="2" height="2" fill="#E8C56B"/><rect x="150" y="56" width="2" height="2" fill="#5E7291"/>
<rect x="0" y="68" width="160" height="4" fill="#10131C"/>
</svg>
""")

PIXEL_QUESTION_PIP_SVG = clean_html("""
<svg class="trio-pip" width="14" height="16" viewBox="0 0 7 8" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" title="Out of scope">
<rect x="2" y="0" width="3" height="1" fill="#181818"/>
<rect x="1" y="1" width="1" height="1" fill="#181818"/>
<rect x="5" y="1" width="1" height="2" fill="#181818"/>
<rect x="4" y="3" width="1" height="1" fill="#181818"/>
<rect x="3" y="4" width="1" height="1" fill="#181818"/>
<rect x="3" y="6" width="1" height="2" fill="#5C5C5C"/>
</svg>
""")

PIXEL_APPLE_PIP_SVG = clean_html("""
<svg class="trio-pip" width="16" height="16" viewBox="0 0 8 8" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" title="Podium prediction mode">
<rect x="4" y="0" width="1" height="2" fill="#181818"/>
<rect x="5" y="1" width="2" height="1" fill="#2D5A3D"/>
<rect x="2" y="2" width="4" height="1" fill="#B04A3A"/>
<rect x="1" y="3" width="6" height="3" fill="#B04A3A"/>
<rect x="2" y="3" width="1" height="1" fill="#F7F7F5" opacity="0.55"/>
<rect x="2" y="6" width="4" height="1" fill="#B04A3A"/>
<rect x="3" y="7" width="2" height="1" fill="#181818" opacity="0.25"/>
</svg>
""")

TRIO_CSS = clean_html("""
<style>
.trio-stage {
position: relative;
display: inline-flex;
align-items: flex-end;
justify-content: center;
cursor: default;
user-select: none;
}
.trio-sprite-wrap {
position: relative;
display: block;
line-height: 0;
flex-shrink: 0;
}
div[data-testid="stMarkdownContainer"] .trio-sprite-wrap img,
.trio-sprite-wrap img {
width: 100% !important;
height: 100% !important;
max-width: none !important;
max-height: none !important;
object-fit: contain !important;
image-rendering: pixelated !important;
image-rendering: crisp-edges !important;
}
.trio-sprite-img {
position: relative;
z-index: 2;
display: block;
image-rendering: pixelated;
image-rendering: crisp-edges;
}
.trio-wings-bg {
position: absolute;
top: 18%;
left: 16%;
width: 68%;
height: 60%;
z-index: 1;
opacity: 0;
pointer-events: none;
transition: opacity 0.24s steps(3, end);
}
@keyframes trio-idle-after-talk {
0%, 99% { opacity: 0; }
100% { opacity: 1; }
}
@keyframes trio-talk-only-brief {
0%, 99% { opacity: 1; }
100% { opacity: 0; visibility: hidden; }
}
.trio-idle-delayed {
animation: trio-idle-after-talk 2.0s steps(1, end) 1 forwards;
}
.trio-talk-brief {
position: absolute;
top: 0;
left: 0;
width: 100%;
height: 100%;
z-index: 2;
display: block;
image-rendering: pixelated;
image-rendering: crisp-edges;
pointer-events: none;
animation: trio-talk-only-brief 2.0s steps(1, end) 1 forwards;
}
/* Retro RPG speech bubble with three bouncing pixel dots */
.trio-rpg-stack {
display: flex;
flex-direction: column;
align-items: center;
gap: 0;
}
.trio-rpg-bubble {
position: relative;
display: inline-flex;
align-items: center;
justify-content: center;
gap: 7px;
min-width: 78px;
height: 36px;
padding: 6px 14px;
background: #FFFFFF;
border: 2px solid #181818;
outline: 1px solid #181818;
outline-offset: 2px;
margin-bottom: 10px;
}
.trio-rpg-bubble::before {
content: "";
position: absolute;
bottom: -9px;
left: 22px;
width: 8px;
height: 8px;
background: #FFFFFF;
border-right: 2px solid #181818;
border-bottom: 2px solid #181818;
transform: rotate(45deg);
}
@keyframes rpg-dot-bounce {
0%, 60%, 100% { transform: translateY(0px); }
30% { transform: translateY(-7px); }
}
.rpg-dot {
display: inline-block;
width: 6px;
height: 6px;
background: #181818;
animation: rpg-dot-bounce 0.9s steps(4, end) infinite;
}
.rpg-dot:nth-child(2) { animation-delay: 0.18s; }
.rpg-dot:nth-child(3) { animation-delay: 0.36s; }
.rpg-q-mark {
font-family: 'IBM Plex Mono', monospace;
font-size: 18px;
font-weight: 600;
line-height: 1;
color: #C43C2E;
display: inline-block;
animation: rpg-dot-bounce 1.1s steps(4, end) infinite;
}
.rpg-hello-text {
font-family: 'IBM Plex Mono', monospace;
font-size: 11px;
font-weight: 600;
letter-spacing: 0.02em;
color: #181818;
white-space: nowrap;
}
@keyframes trio-idle-checkin {
0%, 2% { opacity: 0; transform: translateY(4px); }
4%, 15% { opacity: 1; transform: translateY(0px); }
18%, 100% { opacity: 0; transform: translateY(4px); }
}
.trio-rpg-idle-checkin {
opacity: 0;
animation: trio-idle-checkin 45s steps(3, end) 35s infinite;
}
.trio-cloak-overlay {
position: absolute;
top: 0;
left: 0;
width: 100%;
height: 100%;
z-index: 3;
opacity: 0;
transform: translate(6px, -4px);
pointer-events: none;
image-rendering: pixelated;
image-rendering: crisp-edges;
transition: transform 0.24s steps(3, end), opacity 0.24s steps(3, end);
}
/* Daytime: cape appears on hover. Nighttime (.trio-scout-active): ON by default, DISAPPEARS on hover! */
.trio-stage:hover .trio-cloak-overlay,
.trio-stage.trio-scout-active .trio-cloak-overlay,
.mistral-hero-panel:hover .trio-cloak-overlay,
.mistral-hero-panel.scout-night .trio-cloak-overlay {
opacity: 1;
transform: translate(0px, 0px);
}
.trio-stage.trio-scout-active:hover .trio-cloak-overlay,
.mistral-hero-panel.scout-night:hover .trio-cloak-overlay {
opacity: 0;
transform: translate(6px, -4px);
}
.trio-pip {
position: relative;
z-index: 4;
margin-left: 4px;
margin-bottom: 4px;
flex-shrink: 0;
}

/* Mistral-style architectural pixel-grid computer hero panel */
.mistral-hero-panel {
position: relative;
width: 100%;
border: 1px solid #D6D6D0;
border-bottom: 1px solid #181818;
background-color: #F2F2EE;
background-image:
  linear-gradient(90deg, rgba(24,24,24,0.035) 50%, transparent 50%),
  linear-gradient(0deg,  rgba(24,24,24,0.035) 50%, transparent 50%),
  linear-gradient(to right, #E2E2DC 1px, transparent 1px),
  linear-gradient(to bottom, #E2E2DC 1px, transparent 1px);
background-size: 160px 160px, 160px 160px, 80px 80px, 80px 80px;
padding: 28px 24px 0 24px;
margin: 0 0 16px 0;
overflow: hidden;
transition: background-color 0.24s steps(3, end), color 0.24s steps(3, end);
}
.mistral-hero-panel:hover,
.mistral-hero-panel.scout-night {
background-color: #181818;
background-image:
  linear-gradient(90deg, rgba(247,247,245,0.04) 50%, transparent 50%),
  linear-gradient(0deg,  rgba(247,247,245,0.04) 50%, transparent 50%),
  linear-gradient(to right, rgba(247,247,245,0.07) 1px, transparent 1px),
  linear-gradient(to bottom, rgba(247,247,245,0.07) 1px, transparent 1px);
border-color: #181818;
}
/* At night, hovering the hero flips BACK to daylight mode */
.mistral-hero-panel.scout-night:hover {
background-color: #F2F2EE;
background-image:
  linear-gradient(90deg, rgba(24,24,24,0.035) 50%, transparent 50%),
  linear-gradient(0deg,  rgba(24,24,24,0.035) 50%, transparent 50%),
  linear-gradient(to right, #E2E2DC 1px, transparent 1px),
  linear-gradient(to bottom, #E2E2DC 1px, transparent 1px);
border-color: #D6D6D0;
border-bottom-color: #181818;
}
.mistral-hero-kicker {
text-align: center;
font-family: 'IBM Plex Mono', monospace;
font-size: 11px;
letter-spacing: 0.10em;
text-transform: uppercase;
color: #5C5C5C;
margin-bottom: 8px;
}
.mistral-hero-panel:hover .mistral-hero-kicker,
.mistral-hero-panel.scout-night .mistral-hero-kicker {
color: #B8B8B2;
}
.mistral-hero-panel.scout-night:hover .mistral-hero-kicker {
color: #5C5C5C;
}
.mistral-hero-headline {
text-align: center;
font-family: 'Space Grotesk', sans-serif;
font-weight: 500;
font-size: 2.35rem;
line-height: 1.08;
letter-spacing: -0.025em;
color: #181818;
margin: 0 auto 14px auto;
max-width: 680px;
}
.mistral-hero-panel:hover .mistral-hero-headline,
.mistral-hero-panel.scout-night .mistral-hero-headline {
color: #F7F7F5;
}
.mistral-hero-panel.scout-night:hover .mistral-hero-headline {
color: #181818;
}
.mistral-hero-scene {
display: flex;
align-items: flex-end;
justify-content: center;
gap: 24px;
padding-top: 4px;
}
.hero-computer-svg {
display: block;
image-rendering: pixelated;
image-rendering: crisp-edges;
flex-shrink: 0;
}
.comp-screen-scout { opacity: 0; transition: opacity 0.24s steps(3, end); }
.comp-screen-day   { opacity: 1; transition: opacity 0.24s steps(3, end); }
.mistral-hero-panel:hover .comp-screen-scout,
.mistral-hero-panel.scout-night .comp-screen-scout { opacity: 1; }
.mistral-hero-panel:hover .comp-screen-day,
.mistral-hero-panel.scout-night .comp-screen-day   { opacity: 0; }
.mistral-hero-panel.scout-night:hover .comp-screen-scout { opacity: 0; }
.mistral-hero-panel.scout-night:hover .comp-screen-day   { opacity: 1; }
</style>
""")


def _img_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/gif" if ext == "gif" else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def trio_html_widget(
    asset_path: Path,
    height_px: int = 168,
    force_cloak: bool = False,
    pip: Optional[str] = None,
    night_auto: bool = True,
    show_tooltip: bool = False,
    cloak_path: Optional[Path] = None,
    talk_briefly_path: Optional[Path] = None,
    rpg_thinking: bool = False,
    rpg_question: bool = False,
    idle_checkin: bool = False,
    greeting_once: bool = False,
) -> str:
    """
    Render Trio (no background watermark so he scales large and crisp) with
    wavy animated cape overlay, optional brief talk-then-idle CSS swap,
    RPG bouncing-dots bubble, RPG '?' question bubble, one-time greeting,
    or long-idle 'Any more questions?' check-in bubble.
    """
    data_uri = _img_data_uri(asset_path)
    scout_on = force_cloak or (night_auto and is_scout_watch_night())
    cls = "trio-stage trio-scout-active" if scout_on else "trio-stage"

    h_px = int(height_px)
    w_px = int(round(h_px * (49.0 / 48.0)))

    if cloak_path is not None:
        resolved_cloak = cloak_path
    else:
        gif_cloak = asset_path.parent / "trio_cloak.gif"
        resolved_cloak = gif_cloak if gif_cloak.exists() else (asset_path.parent / "trio_cloak.png")
    cloak_markup = ""
    if resolved_cloak.exists():
        cloak_uri = _img_data_uri(resolved_cloak)
        cloak_markup = (
            f"<img class='trio-cloak-overlay' src='{cloak_uri}' width='{w_px}' height='{h_px}' alt='' "
            f"style='width:{w_px}px !important; height:{h_px}px !important; max-width:none !important;' />"
        )

    base_img_cls = "trio-sprite-img"
    brief_talk_markup = ""
    if talk_briefly_path is not None and talk_briefly_path.exists() and not rpg_thinking and not rpg_question:
        talk_uri = _img_data_uri(talk_briefly_path)
        base_img_cls = "trio-sprite-img trio-idle-delayed"
        brief_talk_markup = (
            f"<img class='trio-talk-brief' src='{talk_uri}' width='{w_px}' height='{h_px}' alt='' "
            f"style='width:{w_px}px !important; height:{h_px}px !important; max-width:none !important;' />"
        )

    pip_html = ""
    if pip == "apple":
        pip_html = PIXEL_APPLE_PIP_SVG

    rpg_html = ""
    if rpg_thinking:
        rpg_html = (
            "<div class='trio-rpg-bubble' aria-label='Generating response'>"
            "<span class='rpg-dot'></span>"
            "<span class='rpg-dot'></span>"
            "<span class='rpg-dot'></span>"
            "</div>"
        )
    elif rpg_question or pip == "question":
        rpg_html = (
            "<div class='trio-rpg-bubble' aria-label='Question'>"
            "<span class='rpg-q-mark'>?</span>"
            "</div>"
        )
    elif greeting_once:
        rpg_html = (
            "<div class='trio-rpg-bubble' aria-label='Greeting'>"
            "<span class='rpg-hello-text'>Hi, I am Trio!</span>"
            "</div>"
        )
    elif idle_checkin:
        # Quiet after every answer; only checks in after 35s of inactivity
        rpg_html = (
            "<div class='trio-rpg-bubble trio-rpg-idle-checkin' aria-label='Idle check-in'>"
            "<span class='rpg-hello-text'>Any more questions?</span>"
            "</div>"
        )

    return clean_html(f"""
<div class="trio-rpg-stack">
{rpg_html}
<div class="{cls}" title="Trio">
<div class="trio-sprite-wrap" style="width:{w_px}px !important; height:{h_px}px !important;">
<img class="{base_img_cls}" src="{data_uri}" width="{w_px}" height="{h_px}" alt="Trio mascot" style="width:{w_px}px !important; height:{h_px}px !important; max-width:none !important;" />
{brief_talk_markup}
{cloak_markup}
</div>
{pip_html}
</div>
</div>
""")


def render_mistral_slider_hero_html(
    assets_dir: Path,
    kicker: str = "MEET TRIO · APERTURE F1 NEO4J GRAPH-RAG CO-PILOT",
    headline_line1: str = "Built for Grounded F1.",
    headline_line2: str = "Ask Trio anything.",
    initial_split_pct: Optional[int] = None,
) -> str:
    """
    Build a standalone interactive Mistral-style pixel-art wipe slider
    (for `streamlit.components.v1.html`) sliding seamlessly between:
      - LEFT:  Morning Pixel City + Daylight Retro Computer + Trio (196px, idle)
      - RIGHT: Night Pixel City   + Dark Glowing Computer   + Trio (196px, wavy cape)
    """
    paths = ensure_trio_assets(assets_dir)
    idle_uri = _img_data_uri(paths["idle"]) if paths.get("idle") else ""
    cloak_path = paths.get("cloak_gif") or paths.get("cloak")
    cloak_uri = _img_data_uri(cloak_path) if cloak_path and cloak_path.exists() else ""

    if initial_split_pct is None:
        split = 28 if is_scout_watch_night() else 72
    else:
        split = max(0, min(100, int(initial_split_pct)))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; -webkit-user-select: none; }}
  html, body {{ width: 100%; height: 100%; background: transparent; overflow: hidden; font-family: 'Space Grotesk', sans-serif; }}
  .slider-shell {{
    position: relative;
    width: 100%;
    height: 392px;
    border: 1px solid #D6D6D0;
    border-bottom: 1px solid #181818;
    overflow: hidden;
    cursor: default;
    --split: {split}%;
  }}
  .scene-layer {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: 22px 24px 0 24px;
    overflow: hidden;
  }}
  .scene-night {{
    clip-path: inset(0 0 0 var(--split));
    z-index: 2;
  }}
  .scene-morning {{
    z-index: 1;
  }}
  .city-bg-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
    pointer-events: none;
  }}
  .pixel-grid-overlay {{
    position: absolute;
    inset: 0;
    z-index: 1;
    pointer-events: none;
    background-image:
      linear-gradient(to right, rgba(24,24,24,0.06) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(24,24,24,0.06) 1px, transparent 1px);
    background-size: 64px 64px;
  }}
  .scene-night .pixel-grid-overlay {{
    background-image:
      linear-gradient(to right, rgba(247,247,245,0.06) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(247,247,245,0.06) 1px, transparent 1px);
  }}
  .hero-copy {{
    position: relative;
    z-index: 3;
    text-align: center;
    pointer-events: none;
  }}
  .hero-kicker {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  .scene-morning .hero-kicker {{ color: #5C5C5C; }}
  .scene-night .hero-kicker   {{ color: #B8C4D8; }}
  .hero-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 500;
    font-size: 2.35rem;
    line-height: 1.08;
    letter-spacing: -0.025em;
  }}
  .scene-morning .hero-title {{ color: #181818; }}
  .scene-night .hero-title   {{ color: #F7F7F5; }}
  .hero-stage {{
    position: relative;
    z-index: 3;
    display: flex;
    align-items: flex-end;
    justify-content: center;
    gap: 22px;
    pointer-events: none;
  }}
  .hero-computer-svg {{
    display: block;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    flex-shrink: 0;
  }}
  .hero-trio-wrap {{
    position: relative;
    width: 204px;
    height: 200px;
    line-height: 0;
    flex-shrink: 0;
  }}
  .hero-trio-base {{
    width: 204px;
    height: 200px;
    display: block;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }}
  .hero-trio-cape {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }}
  .split-bar {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--split);
    width: 1px;
    background: rgba(24,24,24,0.35);
    z-index: 6;
    pointer-events: none;
  }}
  .hero-hello-bubble {{
    position: absolute;
    top: -42px;
    left: 50%;
    transform: translateX(-50%);
    padding: 5px 12px;
    background: #FFFFFF;
    border: 2px solid #181818;
    outline: 1px solid #181818;
    outline-offset: 2px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #181818;
    white-space: nowrap;
    opacity: 0;
    animation: hero-hi-once 4.5s steps(3, end) 1.4s 1 forwards;
  }}
  .hero-hello-bubble::before {{
    content: "";
    position: absolute;
    bottom: -8px;
    left: 22px;
    width: 7px;
    height: 7px;
    background: #FFFFFF;
    border-right: 2px solid #181818;
    border-bottom: 2px solid #181818;
    transform: rotate(45deg);
  }}
  @keyframes hero-hi-once {{
    0% {{ opacity: 0; }}
    12%, 85% {{ opacity: 1; }}
    100% {{ opacity: 0; }}
  }}
</style>
</head>
<body>
<div class="slider-shell" id="heroSlider" aria-label="Morning and Night City scene">
  <div class="scene-layer scene-morning">
    {MORNING_CITY_BG_SVG}
    <div class="pixel-grid-overlay"></div>
    <div class="hero-copy">
      <div class="hero-kicker">{kicker}</div>
      <div class="hero-title">{headline_line1}<br/>{headline_line2}</div>
    </div>
    <div class="hero-stage">
      {PIXEL_COMPUTER_DAY_SVG}
      <div class="hero-trio-wrap">
        <div class="hero-hello-bubble">Hi, I am Trio!</div>
        <img class="hero-trio-base" src="{idle_uri}" alt="Trio morning" />
      </div>
    </div>
  </div>

  <div class="scene-layer scene-night">
    {NIGHT_CITY_BG_SVG}
    <div class="pixel-grid-overlay"></div>
    <div class="hero-copy">
      <div class="hero-kicker">{kicker}</div>
      <div class="hero-title">{headline_line1}<br/>{headline_line2}</div>
    </div>
    <div class="hero-stage">
      {PIXEL_COMPUTER_NIGHT_SVG}
      <div class="hero-trio-wrap">
        <div class="hero-hello-bubble">Hi, I am Trio!</div>
        <img class="hero-trio-base" src="{idle_uri}" alt="Trio night" />
        <img class="hero-trio-cape" src="{cloak_uri}" alt="" />
      </div>
    </div>
  </div>

  <div class="split-bar" id="splitBar"></div>
</div>
<script>
(function() {{
  const el = document.getElementById('heroSlider');
  let target = {split};
  let current = {split};
  let rafId = null;

  function render() {{
    const diff = target - current;
    if (Math.abs(diff) < 0.08) {{
      current = target;
      el.style.setProperty('--split', current.toFixed(2) + '%');
      rafId = null;
      return;
    }}
    current += diff * 0.24;
    el.style.setProperty('--split', current.toFixed(2) + '%');
    rafId = requestAnimationFrame(render);
  }}

  function setFromClientX(clientX) {{
    const rect = el.getBoundingClientRect();
    let pct = ((clientX - rect.left) / rect.width) * 100;
    target = Math.max(0, Math.min(100, pct));
    if (!rafId) rafId = requestAnimationFrame(render);
  }}

  el.addEventListener('pointermove', (e) => setFromClientX(e.clientX));
  el.addEventListener('mousemove',   (e) => setFromClientX(e.clientX));
  el.addEventListener('touchmove',   (e) => {{
    if (e.touches && e.touches.length) setFromClientX(e.touches[0].clientX);
  }}, {{ passive: true }});
}})();
</script>
</body>
</html>"""


def render_mistral_computer_hero(
    trio_asset_path: Path,
    kicker: str = "APERTURE F1 TELEMETRY · NEO4J KG + MILESTONE 1",
    headline_line1: str = "Built for Grounded F1.",
    headline_line2: str = "Ask Trio anything.",
    force_scout: bool = False,
    night_auto: bool = True,
    pip: Optional[str] = None,
) -> str:
    """Fallback static CSS hero markup (kept for compatibility and markdown checks)."""
    scout_on = force_scout or (night_auto and is_scout_watch_night())
    panel_cls = "mistral-hero-panel scout-night" if scout_on else "mistral-hero-panel"
    trio_big = trio_html_widget(
        trio_asset_path,
        height_px=196,
        force_cloak=scout_on,
        pip=pip,
        night_auto=False,
        show_tooltip=False,
    )
    return clean_html(f"""
<div class="{panel_cls}">
<div class="mistral-hero-kicker">{kicker}</div>
<div class="mistral-hero-headline">{headline_line1}<br/>{headline_line2}</div>
<div class="mistral-hero-scene">
{PIXEL_COMPUTER_SVG}
{trio_big}
</div>
</div>
""")


def generate_trio_preview_html(assets_dir: Path, out_html: Path) -> Path:
    """
    Generate standalone Firefox preview (logs/trio_preview.html) showing:
    1. Interactive Morning City <-> Night City Mistral-style wipe slider
    2. Trio idle + random greeting, Trio generating RPG '...', & Blushing Trio RPG '?'
    """
    paths = ensure_trio_assets(assets_dir)
    assert paths["idle"] is not None and paths["talk"] is not None and paths["blush"] is not None

    slider_doc = render_mistral_slider_hero_html(assets_dir, initial_split_pct=35)
    import html as _html
    slider_srcdoc = _html.escape(slider_doc, quote=True)

    idle_box = trio_html_widget(paths["idle"], height_px=168, force_cloak=False, night_auto=False, greeting_once=True)
    talk_box = trio_html_widget(paths["talk"], height_px=168, force_cloak=False, night_auto=False, rpg_thinking=True)
    blush_box = trio_html_widget(paths["blush"], height_px=168, force_cloak=False, night_auto=False, rpg_question=True)

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Trio Morning/Night Slider &amp; Expressions Preview</title>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500&display=swap" rel="stylesheet">
  {TRIO_CSS}
  <style>
    body {{
      background: #F7F7F5;
      color: #181818;
      font-family: 'Space Grotesk', sans-serif;
      max-width: 980px;
      margin: 28px auto;
      padding: 0 24px 60px 24px;
    }}
    .lbl {{
      font-family: 'IBM Plex Mono', monospace;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #5C5C5C;
      margin: 22px 0 8px 0;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      border-top: 1px solid #D6D6D0;
      border-bottom: 1px solid #D6D6D0;
    }}
    .cell {{
      padding: 24px 16px 28px 16px;
      border-right: 1px solid #D6D6D0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: flex-end;
      gap: 14px;
      min-height: 280px;
    }}
    .cell:last-child {{ border-right: none; }}
    .note {{ font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: #5C5C5C; text-align: center; }}
  </style>
</head>
<body>
  <div class="lbl">01 · INTERACTIVE MORNING CITY / NIGHT CITY SLIDE BAR (DRAG LEFT OR RIGHT)</div>
  <iframe srcdoc="{slider_srcdoc}" style="width:100%; height:402px; border:none; display:block;"></iframe>

  <div class="lbl">02 · EXPRESSIVE TRIO SPRITES (168PX · NO BOTTOM LINE · NO BACKGROUND WINGS)</div>
  <div class="grid">
    <div class="cell">
      <div class="note">IDLE + RANDOM "HI, I AM TRIO!"</div>
      {idle_box}
    </div>
    <div class="cell">
      <div class="note">GENERATING · RPG BOUNCING "..."</div>
      {talk_box}
    </div>
    <div class="cell">
      <div class="note">BLUSHING TRIO · RPG "?" BUBBLE</div>
      {blush_box}
    </div>
  </div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html
