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


def _save_pixel_gif(frames: List[Image.Image], out_path: Path, durations_ms: List[int]) -> None:
    p_frames = [_rgba_to_gif_frame(f) for f in frames]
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
    cloak_png_path = assets_dir / "trio_cloak.png"
    idle_path = assets_dir / "trio_idle.gif"
    talk_gif_path = assets_dir / "trio_talk.gif"

    if not source.exists():
        return {
            "source": None, "clean": None, "blink": None,
            "talk_png": None, "cloak": None, "idle": None, "talk": None,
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
    if force_rebuild or not cloak_png_path.exists():
        _make_default_cloak_png(cleaned.size).save(cloak_png_path, format="PNG")

    blink_img = _resize_if_needed(Image.open(blink_path).convert("RGBA"), cleaned.size)
    talk_img = _resize_if_needed(Image.open(talk_png_path).convert("RGBA"), cleaned.size)

    idle_deps_mtime = max(clean_path.stat().st_mtime, blink_path.stat().st_mtime)
    talk_deps_mtime = max(clean_path.stat().st_mtime, talk_png_path.stat().st_mtime, blink_path.stat().st_mtime)

    if force_rebuild or (not idle_path.exists()) or (idle_path.stat().st_mtime < idle_deps_mtime):
        breathe = _make_breathe_frame(cleaned)
        idle_frames = [cleaned, breathe, cleaned, blink_img, cleaned, breathe, blink_img, cleaned]
        idle_durations = [800, 700, 750, 150, 900, 700, 140, 500]
        _save_pixel_gif(idle_frames, idle_path, idle_durations)

    if force_rebuild or (not talk_gif_path.exists()) or (talk_gif_path.stat().st_mtime < talk_deps_mtime):
        talk_frames = [cleaned, talk_img, cleaned, talk_img, blink_img, talk_img]
        talk_durations = [210, 180, 160, 210, 140, 190]
        _save_pixel_gif(talk_frames, talk_gif_path, talk_durations)

    return {
        "source": source,
        "clean": clean_path,
        "blink": blink_path,
        "talk_png": talk_png_path,
        "cloak": cloak_png_path,
        "idle": idle_path,
        "talk": talk_gif_path,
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

# Retro Mistral-inspired pixel desktop computer monitor (sits beside Trio in the top hero panel!)
PIXEL_COMPUTER_SVG = clean_html("""
<svg class="hero-computer-svg" width="156" height="140" viewBox="0 0 39 35" shape-rendering="crispEdges" xmlns="http://www.w3.org/2000/svg" aria-label="Retro telemetry terminal">
<!-- Outer monitor bezel -->
<rect x="2" y="2" width="35" height="23" fill="#FFFFFF"/>
<rect x="2" y="2" width="35" height="1" fill="#D6D6D0"/>
<rect x="36" y="2" width="1" height="23" fill="#D6D6D0"/>
<rect x="2" y="24" width="35" height="1" fill="#C8C8C0"/>
<!-- Screen cavity -->
<rect x="4" y="4" width="31" height="18" fill="#EEEEEC"/>
<rect x="4" y="4" width="31" height="1" fill="#D6D6D0"/>
<rect x="4" y="4" width="1" height="18" fill="#D6D6D0"/>
<!-- Default screen: monochrome pixel Aperture iris + telemetry lines -->
<g class="comp-screen-day">
<rect x="17" y="7" width="5" height="1" fill="#181818"/>
<rect x="15" y="8" width="9" height="1" fill="#181818"/>
<rect x="14" y="9" width="11" height="5" fill="#181818"/>
<rect x="15" y="14" width="9" height="1" fill="#181818"/>
<rect x="17" y="15" width="5" height="1" fill="#181818"/>
<!-- Inner octagonal aperture cutout + slits -->
<rect x="18" y="10" width="3" height="3" fill="#EEEEEC"/>
<rect x="19" y="8" width="1" height="2" fill="#EEEEEC"/>
<rect x="19" y="13" width="1" height="2" fill="#EEEEEC"/>
<rect x="15" y="11" width="3" height="1" fill="#EEEEEC"/>
<rect x="21" y="11" width="3" height="1" fill="#EEEEEC"/>
<!-- Subtle steel-blue telemetry bar along screen bottom -->
<rect x="7" y="18" width="8" height="1" fill="#5E7291"/>
<rect x="16" y="18" width="5" height="1" fill="#181818"/>
<rect x="22" y="18" width="10" height="1" fill="#D6D6D0"/>
</g>
<!-- Alternate dark CRT screen -->
<g class="comp-screen-scout">
<rect x="4" y="4" width="31" height="18" fill="#181818"/>
<rect x="14" y="7" width="4" height="2" fill="#5E7291"/>
<rect x="15" y="9" width="4" height="2" fill="#5E7291"/>
<rect x="16" y="11" width="3" height="3" fill="#5E7291"/>
<rect x="21" y="7" width="4" height="2" fill="#F7F7F5"/>
<rect x="20" y="9" width="4" height="2" fill="#F7F7F5"/>
<rect x="20" y="11" width="3" height="3" fill="#F7F7F5"/>
<rect x="18" y="14" width="3" height="2" fill="#2D5A3D"/>
<rect x="8" y="18" width="6" height="1" fill="#2D5A3D"/>
<rect x="16" y="18" width="15" height="1" fill="#5E7291"/>
</g>
<!-- Power LED pixel -->
<rect x="33" y="23" width="1" height="1" fill="#5E7291"/>
<!-- Monitor stand neck & curved retro base (Mistral computer silhouette) -->
<rect x="14" y="25" width="7" height="3" fill="#D6D6D0"/>
<rect x="16" y="25" width="5" height="3" fill="#E6E6E2"/>
<rect x="11" y="28" width="11" height="3" fill="#E6E6E2"/>
<rect x="11" y="28" width="3" height="3" fill="#D6D6D0"/>
<rect x="7" y="31" width="21" height="3" fill="#EFEFED"/>
<rect x="7" y="33" width="21" height="1" fill="#D6D6D0"/>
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
display: inline-block;
line-height: 0;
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
inset: -14% -20% -6% -20%;
width: 140%;
height: 120%;
z-index: 1;
opacity: 0;
pointer-events: none;
transition: opacity 0.24s steps(3, end);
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
.trio-stage:hover .trio-wings-bg,
.trio-stage.trio-scout-active .trio-wings-bg,
.mistral-hero-panel:hover .trio-wings-bg,
.mistral-hero-panel.scout-night .trio-wings-bg {
opacity: 0.22;
}
.trio-stage:hover .trio-cloak-overlay,
.trio-stage.trio-scout-active .trio-cloak-overlay,
.mistral-hero-panel:hover .trio-cloak-overlay,
.mistral-hero-panel.scout-night .trio-cloak-overlay {
opacity: 1;
transform: translate(0px, 0px);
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
</style>
""")


def _img_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = "image/gif" if ext == "gif" else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def trio_html_widget(
    asset_path: Path,
    height_px: int = 56,
    force_cloak: bool = False,
    pip: Optional[str] = None,
    night_auto: bool = True,
    show_tooltip: bool = True,
    cloak_path: Optional[Path] = None,
) -> str:
    """Render Trio with pixel-crisp rendering, Wings of Freedom watermark, and Krita-editable cloak PNG."""
    data_uri = _img_data_uri(asset_path)
    scout_on = force_cloak or (night_auto and is_scout_watch_night())
    cls = "trio-stage trio-scout-active" if scout_on else "trio-stage"

    resolved_cloak = cloak_path if cloak_path is not None else (asset_path.parent / "trio_cloak.png")
    cloak_markup = ""
    if resolved_cloak.exists():
        cloak_uri = _img_data_uri(resolved_cloak)
        cloak_markup = f"<img class='trio-cloak-overlay' src='{cloak_uri}' alt='' />"

    pip_html = ""
    if pip == "question":
        pip_html = PIXEL_QUESTION_PIP_SVG
    elif pip == "apple":
        pip_html = PIXEL_APPLE_PIP_SVG

    return clean_html(f"""
<div class="{cls}" title="Trio">
<div class="trio-sprite-wrap" style="height:{int(height_px)}px;">
{WINGS_OF_FREEDOM_WATERMARK_SVG}
<img class="trio-sprite-img" src="{data_uri}" alt="Trio mascot" style="height:{int(height_px)}px; width:auto;" />
{cloak_markup}
</div>
{pip_html}
</div>
""")


def render_mistral_computer_hero(
    trio_asset_path: Path,
    kicker: str = "APERTURE F1 TELEMETRY · NEO4J KG + MILESTONE 1",
    headline_line1: str = "Built for Grounded F1.",
    headline_line2: str = "Ask Trio anything.",
    force_scout: bool = False,
    night_auto: bool = True,
    pip: Optional[str] = None,
) -> str:
    """
    Build the Mistral-inspired top computer-scene hero panel featuring a large
    Trio (152px) perched beside a retro pixel-art telemetry computer monitor
    on a subtle tonal pixel grid. Hovering (or night watch >= 18:00) triggers
    the dark Scout Watch mode + flowing Survey Corps cape!
    """
    scout_on = force_scout or (night_auto and is_scout_watch_night())
    panel_cls = "mistral-hero-panel scout-night" if scout_on else "mistral-hero-panel"
    trio_big = trio_html_widget(
        trio_asset_path,
        height_px=152,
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
    1. The full Mistral-style computer scene top panel (hover for Scout Watch!)
    2. Trio idle (blinking + breathing), Trio talking (beak opening), & flowing cape
    """
    paths = ensure_trio_assets(assets_dir)
    assert paths["idle"] is not None and paths["talk"] is not None and paths["clean"] is not None

    hero_day = render_mistral_computer_hero(paths["idle"], force_scout=False, night_auto=False)
    hero_night = render_mistral_computer_hero(paths["idle"], force_scout=True, night_auto=False)
    idle_box = trio_html_widget(paths["idle"], height_px=132, force_cloak=False, night_auto=False)
    talk_box = trio_html_widget(paths["talk"], height_px=132, force_cloak=False, night_auto=False)
    scout_box = trio_html_widget(paths["idle"], height_px=132, force_cloak=True, night_auto=False)

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Trio Computer Scene &amp; Cape Preview</title>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@400;500&display=swap" rel="stylesheet">
  {TRIO_CSS}
  <style>
    body {{
      background: #F7F7F5;
      color: #181818;
      font-family: 'Space Grotesk', sans-serif;
      max-width: 980px;
      margin: 32px auto;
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
      padding: 24px 16px 32px 16px;
      border-right: 1px solid #D6D6D0;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 16px;
    }}
    .cell:last-child {{ border-right: none; }}
    .perch {{
      width: 100%;
      border-bottom: 1px solid #181818;
      display: flex;
      justify-content: center;
      padding-top: 8px;
    }}
    .note {{ font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: #5C5C5C; text-align: center; }}
  </style>
</head>
<body>
  <div class="lbl">01 · MISTRAL-STYLE TOP COMPUTER HERO PANEL (HOVER FOR SCOUT WATCH NIGHT MODE)</div>
  {hero_day}

  <div class="lbl">02 · SCOUT WATCH NIGHT MODE PREVIEW (AUTO AFTER 18:00 OR ON HOVER)</div>
  {hero_night}

  <div class="lbl">03 · INDIVIDUAL SPRITES (EDIT ASSETS/TRIO_CLOAK.PNG, TRIO_TALK.PNG, TRIO_BLINK.PNG IN KRITA)</div>
  <div class="grid">
    <div class="cell">
      <div class="note">TRIO IDLE (BLINK + BREATHE)</div>
      <div class="perch">{idle_box}</div>
    </div>
    <div class="cell">
      <div class="note">TRIO TALKING (BEAK OPEN)</div>
      <div class="perch">{talk_box}</div>
    </div>
    <div class="cell">
      <div class="note">FLOWING SURVEY CORPS CAPE</div>
      <div class="perch">{scout_box}</div>
    </div>
  </div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html
