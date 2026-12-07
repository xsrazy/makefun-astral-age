#!/usr/bin/env python3
"""Astral Age Sprint — procedural 60s vertical fantasy pilot.

Everything (visuals + audio) is generated procedurally with numpy/PIL/ffmpeg:
no downloaded clips, music, artwork, real people, or third-party characters.

Pipeline: render 1440 frames at 540x960 (24 fps) -> pipe rawvideo to ffmpeg
-> lanczos upscale to 1080x1920, H.264 + AAC synth-pad audio -> video.mp4
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960
FPS = 24
DUR = 60
NFRAMES = FPS * DUR
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- palette
DEEP = (13, 8, 32)        # deep violet sky
MAGENTA = (190, 60, 160)
PINK = (255, 110, 190)
CYAN = (80, 230, 255)
CYAN_DIM = (40, 140, 190)
SILVER = (200, 205, 225)
CHROME_DARK = (70, 76, 110)
CLOAK = (13, 10, 26)
RIM = (168, 120, 255)

FONT_BIG = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 58)
FONT_SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)

# ---------------------------------------------------------------- stars
N_STARS = 420
STAR_X = rng.uniform(0, W, N_STARS)
STAR_Y = rng.uniform(0, H, N_STARS)
STAR_R = rng.choice([1, 1, 1, 2, 2, 3], N_STARS)
STAR_B = rng.uniform(0.35, 1.0, N_STARS)
STAR_PH = rng.uniform(0, 2 * math.pi, N_STARS)
STAR_SP = rng.uniform(0.4, 1.6, N_STARS)
STAR_TINT = rng.choice([0, 1, 2], N_STARS)  # 0 white, 1 cyan, 2 pink
BRIGHT_IDX = np.argsort(STAR_B)[-70:]  # twinkling bright stars drawn per frame

# static dim star layer (baked once)
_star_img = Image.new("RGB", (W, H), (0, 0, 0))
_sd = ImageDraw.Draw(_star_img)
for i in range(N_STARS):
    if i in set(BRIGHT_IDX.tolist()):
        continue
    b = STAR_B[i]
    c = [(255, 255, 255), (150, 230, 255), (255, 170, 220)][STAR_TINT[i]]
    col = tuple(int(v * b * 0.75) for v in c)
    r = STAR_R[i]
    _sd.ellipse([STAR_X[i] - r, STAR_Y[i] - r, STAR_X[i] + r, STAR_Y[i] + r], fill=col)
STAR_LAYER = np.asarray(_star_img).astype(np.float32)

# ---------------------------------------------------------------- nebula
# coarse-grid gaussian blobs, rendered per frame at low res and upscaled
NW, NH = 120, 213
_ny, _nx = np.mgrid[0:NH, 0:NW].astype(np.float32)
_ny /= NH
_nx /= NW


def nebula_params(shot):
    """(cx, cy, sx, sy, color, drift_x, drift_y) per blob, per shot."""
    base = [
        (0.30, 0.28, 0.34, 0.20, (120, 40, 170), 0.004, 0.002),
        (0.72, 0.20, 0.30, 0.16, (190, 50, 150), -0.003, 0.003),
        (0.55, 0.55, 0.38, 0.24, (60, 30, 140), 0.002, -0.002),
        (0.15, 0.70, 0.30, 0.18, (30, 90, 170), 0.003, -0.004),
        (0.85, 0.75, 0.26, 0.16, (200, 70, 120), -0.002, 0.002),
    ]
    if shot == 5:  # dawn finale: warmer
        base = [(c[0], c[1], c[2], c[3],
                 (min(255, c[4][0] + 70), c[4][1] + 30, max(60, c[4][2] - 40)),
                 c[5], c[6]) for c in base]
    if shot == 2:  # constellation close-up: deeper, denser
        base = [(c[0], c[1], c[2] * 1.15, c[3] * 1.15, c[4], c[5], c[6]) for c in base]
    return base


def nebula_layer(shot, t):
    img = np.zeros((NH, NW, 3), dtype=np.float32)
    for cx, cy, sx, sy, col, dx, dy in nebula_params(shot):
        gx = (( _nx - (cx + dx * t)) / sx) ** 2
        gy = ((_ny - (cy + dy * t)) / sy) ** 2
        g = np.exp(-(gx + gy) * 2.2)
        for ch in range(3):
            img[:, :, ch] += g * col[ch] * 0.55
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    return np.asarray(im).astype(np.float32)


# per-shot sky gradient (top, bottom)
SKY = {
    0: ((10, 5, 30), (52, 16, 74)),
    1: ((8, 6, 34), (40, 18, 80)),
    2: ((5, 4, 24), (30, 12, 60)),
    3: ((10, 6, 32), (58, 18, 78)),
    4: ((8, 5, 30), (48, 14, 70)),
    5: ((16, 8, 38), (86, 34, 78)),
}


def sky_gradient(shot):
    top = np.array(SKY[shot][0], dtype=np.float32)
    bot = np.array(SKY[shot][1], dtype=np.float32)
    f = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    grad = top[None, None, :] * (1 - f) + bot[None, None, :] * f
    return np.repeat(np.repeat(grad, W, axis=1), 1, axis=2)


def add_glow(base_img, glow_img, strength=1.0):
    """Screen-blend a blurred glow layer onto the base PIL image."""
    base = np.asarray(base_img).astype(np.float32)
    glow = np.asarray(glow_img).astype(np.float32) * strength
    out = 255.0 - (255.0 - base) * (255.0 - np.clip(glow, 0, 255)) / 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def draw_ringed_planet(img, glow, cx, cy, r, t):
    """Purple ringed planet with a soft glow halo."""
    d = ImageDraw.Draw(img)
    gd = ImageDraw.Draw(glow)
    # halo
    gd.ellipse([cx - r * 1.7, cy - r * 1.7, cx + r * 1.7, cy + r * 1.7],
               fill=(70, 30, 120))
    # body: concentric bands
    for k in range(12, 0, -1):
        rr = r * k / 12.0
        shade = int(70 + 90 * (1 - k / 12.0))
        col = (shade + 60, int(shade * 0.45), int(shade * 1.25))
        d.ellipse([cx - rr, cy - rr * 0.92, cx + rr, cy + rr * 0.92],
                  fill=(min(255, col[0]), min(255, col[1]), min(255, col[2])))
    # ring on its own layer, rotated
    ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring)
    for wdt, alpha in ((16, 90), (10, 150), (5, 220)):
        rd.ellipse([cx - r * 2.1, cy - r * 0.42 - wdt // 2,
                    cx + r * 2.1, cy + r * 0.42 + wdt // 2],
                   outline=(210, 190, 255, alpha), width=wdt)
    ring = ring.rotate(-16, center=(cx, cy), resample=Image.BICUBIC)
    img.paste(Image.alpha_composite(img.convert("RGBA"), ring).convert("RGB"), (0, 0))
    # shadow crescent
    d.ellipse([cx - r, cy - r * 0.92, cx + r * 0.35, cy + r * 0.92], fill=(24, 10, 48))


def draw_chrome_pyramid(d, cx, base_y, size, t, tilt=0.0):
    """Floating chrome pyramid: shaded triangular faces + glow edge."""
    apex = (cx, base_y - size)
    left = (cx - size * 0.62, base_y)
    right = (cx + size * 0.62, base_y)
    mid = (cx, base_y - size * 0.08)
    d.polygon([apex, left, mid], fill=(150, 158, 195))
    d.polygon([apex, mid, right], fill=(215, 220, 240))
    d.polygon([left, right, mid], fill=(88, 92, 130))
    d.line([apex, left, right, apex], fill=(235, 225, 255), width=2)
    d.line([apex, mid], fill=(255, 255, 255), width=1)


def draw_monolith(d, x, base_y, wdt, hgt, tint):
    top = base_y - hgt
    d.polygon([(x, base_y), (x + wdt, base_y), (x + wdt, top + 14), (x + wdt * 0.72, top),
               (x + wdt * 0.28, top), (x, top + 14)], fill=tint)
    d.line([(x, base_y), (x, top + 14), (x + wdt * 0.28, top)], fill=(220, 220, 245), width=2)
    d.line([(x + wdt * 0.72, top), (x + wdt, top + 14)], fill=(150, 150, 190), width=2)


def draw_sigil(img, glow, cx, cy, r, rot, alpha=1.0):
    """Rotating glowing sigil: circles + star polygon + rune ticks."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    a = int(200 * alpha)
    for rr, wd in ((r, 3), (r * 0.78, 2), (r * 0.45, 2)):
        ld.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                   outline=(190, 150, 255, a), width=wd)
    pts = []
    for k in range(8):
        ang = rot + k * math.pi / 4
        rr = r * (1.0 if k % 2 == 0 else 0.45)
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    ld.polygon(pts, outline=(150, 230, 255, a))
    for k in range(12):
        ang = rot * 1.7 + k * math.pi / 6
        x1 = cx + r * 0.86 * math.cos(ang)
        y1 = cy + r * 0.86 * math.sin(ang)
        x2 = cx + r * 1.02 * math.cos(ang)
        y2 = cy + r * 1.02 * math.sin(ang)
        ld.line([x1, y1, x2, y2], fill=(255, 180, 230, a), width=3)
    layer = layer.rotate(math.degrees(-rot * 0.35), center=(cx, cy), resample=Image.BICUBIC)
    glow.paste(Image.alpha_composite(glow.convert("RGBA"), layer).convert("RGB"), (0, 0))
    img.paste(Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB"), (0, 0))


# ---------------------------------------------------------------- traveller
def draw_traveller(img, glow, cx, base_y, s=1.0, staff_angle=-28.0,
                  orb_glow=1.0, walk=0.0, rim=True):
    """ONE canonical hooded traveller, reused in every shot.

    Dark cloak #0d0a1a, violet rim light, hood, staff with cyan orb.
    cx/base_y = ground point under the cloak hem. s = scale.
    staff_angle: degrees from vertical (negative = leaning left).
    walk: 0..1 bob phase while walking.
    """
    d = ImageDraw.Draw(img)
    gd = ImageDraw.Draw(glow)
    bob = math.sin(walk * 2 * math.pi) * 3 * s if walk else 0.0
    y0 = base_y - 250 * s + bob            # top of head
    shoulder_y = y0 + 52 * s
    hem_y = base_y + bob * 0.4
    # cloak body: shoulders -> flared hem with slight wave
    hem_wave = math.sin(walk * 2 * math.pi + 1.2) * 4 * s if walk else 0.0
    cloak = [
        (cx - 26 * s, shoulder_y),
        (cx + 26 * s, shoulder_y),
        (cx + 40 * s, shoulder_y + 90 * s),
        (cx + 52 * s + hem_wave, hem_y),
        (cx + 20 * s, hem_y),
        (cx, hem_y - 6 * s),
        (cx - 20 * s, hem_y),
        (cx - 52 * s - hem_wave, hem_y),
        (cx - 40 * s, shoulder_y + 90 * s),
    ]
    d.polygon(cloak, fill=CLOAK)
    # hood: rounded hood + pointed tip
    d.ellipse([cx - 30 * s, y0 - 4 * s, cx + 30 * s, y0 + 56 * s], fill=CLOAK)
    d.polygon([(cx - 28 * s, y0 + 18 * s), (cx + 4 * s, y0 - 26 * s),
               (cx + 30 * s, y0 + 22 * s)], fill=CLOAK)
    # face shadow (dark void under hood)
    d.ellipse([cx - 15 * s, y0 + 14 * s, cx + 15 * s, y0 + 42 * s], fill=(3, 2, 8))
    # two faint star-eyes
    for ex in (-6, 6):
        d.ellipse([cx + ex * s - 1.5 * s, y0 + 26 * s - 1.5 * s,
                   cx + ex * s + 1.5 * s, y0 + 26 * s + 1.5 * s], fill=(190, 220, 255))
    if rim:
        # violet rim light along the left cloak edge + hood rim
        d.line([(cx - 26 * s, shoulder_y), (cx - 40 * s, shoulder_y + 90 * s),
                (cx - 52 * s, hem_y)], fill=RIM, width=max(2, int(3 * s)))
        d.arc([cx - 30 * s, y0 - 4 * s, cx + 30 * s, y0 + 56 * s],
              start=150, end=250, fill=RIM, width=max(2, int(3 * s)))
    # staff: from hand up at staff_angle, orb on top
    hx, hy = cx + 34 * s, shoulder_y + 62 * s
    ang = math.radians(staff_angle)
    L = 205 * s
    ox = hx + math.sin(ang) * L
    oy = hy - math.cos(ang) * L
    d.line([hx, hy + 30 * s, ox, oy], fill=(38, 30, 66), width=max(3, int(5 * s)))
    d.line([hx, hy + 30 * s, ox, oy], fill=(120, 100, 170), width=1)
    # orb glow on glow layer + bright core
    orad = 17 * s * (0.9 + 0.15 * orb_glow)
    gd.ellipse([ox - orad * 4, oy - orad * 4, ox + orad * 4, oy + orad * 4],
               fill=(int(40 * orb_glow), int(150 * orb_glow), int(170 * orb_glow)))
    d.ellipse([ox - orad, oy - orad, ox + orad, oy + orad], fill=(150, 240, 255))
    d.ellipse([ox - orad * 0.45, oy - orad * 0.45, ox + orad * 0.45, oy + orad * 0.45],
              fill=(235, 255, 255))


def draw_portal(img, glow, cx, cy, rx, ry, openness, t):
    """Stargate: concentric glowing ellipses, swirling inner light."""
    gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(img)
    pulse = 1 + 0.06 * math.sin(t * 2.4)
    for k, (rr, col) in enumerate(((1.0, (90, 40, 170)), (0.82, (150, 80, 230)),
                                   (0.62, (90, 220, 255)), (0.42, (220, 250, 255)))):
        a = openness * (0.85 - 0.12 * k)
        gd.ellipse([cx - rx * rr * pulse, cy - ry * rr * pulse,
                    cx + rx * rr * pulse, cy + ry * rr * pulse],
                   fill=tuple(int(v * a) for v in col))
    # swirl arcs inside
    for k in range(5):
        ang0 = t * 1.5 + k * math.pi * 2 / 5
        d.arc([cx - rx * 0.55, cy - ry * 0.55, cx + rx * 0.55, cy + ry * 0.55],
              start=math.degrees(ang0), end=math.degrees(ang0 + 1.9),
              fill=(200, 240, 255), width=4)
    d.ellipse([cx - rx * 0.30, cy - ry * 0.30, cx + rx * 0.30, cy + ry * 0.30],
              fill=(235, 250, 255))


def ground_haze(img, y, color, alpha=70):
    """Soft horizontal haze band near the ground."""
    band = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(band)
    bd.rectangle([0, y - 26, W, y + 40], fill=color + (alpha,))
    band = band.filter(ImageFilter.GaussianBlur(18))
    img.paste(Image.alpha_composite(img.convert("RGBA"), band).convert("RGB"), (0, 0))


# ---------------------------------------------------------------- per-shot frame
def render_frame(fi):
    t = fi / FPS
    shot = min(5, int(t // 10))
    st = t - shot * 10          # time inside shot
    u = st / 10.0               # 0..1 progress inside shot

    base = sky_gradient(shot)
    base = np.clip(base + nebula_layer(shot, t) * 0.9 + STAR_LAYER, 0, 255)
    img = Image.fromarray(base.astype(np.uint8))
    glow = Image.new("RGB", (W, H), (0, 0, 0))

    if shot == 0:
        # OPENING: traveller centre facing ringed planet + rotating sigil
        draw_ringed_planet(img, glow, W // 2, 300, 150, t)
        draw_sigil(img, glow, W // 2, 330, 210, t * 0.12, alpha=0.55 + 0.15 * math.sin(t * 0.8))
        ground_haze(img, 700, (90, 50, 140), 60)
        draw_traveller(img, glow, W // 2, 760, s=1.0, staff_angle=-28 + 2 * math.sin(t * 0.5),
                       orb_glow=0.8 + 0.2 * math.sin(t * 1.3))
    elif shot == 1:
        # WALK across chrome geometry landscape
        cx = int(W * (0.30 + 0.40 * u))
        for (mx, my, mw, mh, tint) in ((60, 800, 70, 260, (52, 56, 92)),
                                       (430, 820, 84, 330, (44, 48, 84)),
                                       (330, 790, 56, 190, (66, 70, 112))):
            draw_monolith(ImageDraw.Draw(img), mx, my, mw, mh, tint)
        draw_chrome_pyramid(ImageDraw.Draw(img), 120, 430, 62, t)
        draw_chrome_pyramid(ImageDraw.Draw(img), 430, 330, 46, t)
        draw_chrome_pyramid(ImageDraw.Draw(img), 250, 250, 34, t)
        ground_haze(img, 780, (70, 60, 140), 70)
        draw_traveller(img, glow, cx, 800, s=0.92, staff_angle=-20,
                       orb_glow=0.7, walk=u * 6)
    elif shot == 2:
        # CLOSE-UP nebula + constellation sigil forming from stars
        d = ImageDraw.Draw(img)
        # constellation: fixed star points connected as they light up
        pts = [(90, 300), (180, 210), (300, 250), (390, 170), (460, 300),
               (350, 380), (210, 400), (120, 470), (300, 500), (430, 470)]
        n_on = int(2 + u * 8)
        for a, b in zip(pts, pts[1:]):
            if pts.index(b) <= n_on:
                d.line([a, b], fill=(150, 220, 255), width=2)
        for i, p in enumerate(pts):
            if i <= n_on:
                rr = 5 if i % 3 == 0 else 3
                d.ellipse([p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr],
                          fill=(220, 245, 255))
                gd = ImageDraw.Draw(glow)
                gd.ellipse([p[0] - rr * 3, p[1] - rr * 3, p[0] + rr * 3, p[1] + rr * 3],
                           fill=(40, 90, 140))
        draw_sigil(img, glow, W // 2, 330, 150, t * 0.10, alpha=0.35 + 0.6 * u)
        draw_traveller(img, glow, W // 2, 900, s=0.62, staff_angle=-28,
                       orb_glow=0.6 + 0.4 * u)
    elif shot == 3:
        # STAFF RAISED: bright cyan orb, ring of chrome pyramids
        rise = min(1.0, u * 2.5)          # staff lifts in first 4s
        ang = -28 - 42 * rise
        orb = 0.8 + 1.4 * rise + 0.3 * math.sin(t * 2.0)
        for k in range(6):
            px = W // 2 + int(185 * math.cos(k * math.pi / 3 + 0.25))
            py = 700 + int(52 * math.sin(k * math.pi / 3 + 0.25))
            draw_chrome_pyramid(ImageDraw.Draw(img), px, py, 30, t)
        draw_ringed_planet(img, glow, 110, 180, 62, t)
        ground_haze(img, 720, (60, 90, 160), 60)
        draw_traveller(img, glow, W // 2, 780, s=1.05, staff_angle=ang,
                       orb_glow=orb)
    elif shot == 4:
        # PORTAL opens, traveller steps toward the light
        open_ = min(1.0, u * 3.0)
        draw_portal(img, glow, W // 2, 430, 190 * open_ + 30, 260 * open_ + 40,
                    open_, t)
        ground_haze(img, 760, (110, 70, 170), 70)
        step = 0.12 * u
        draw_traveller(img, glow, int(W // 2 + 40 - 40 * u), int(800 - 30 * u),
                       s=0.95 + step, staff_angle=-24, orb_glow=0.9, walk=u * 5)
    else:
        # FINALE: same framing as shot 1, dawn nebula, title fades in
        draw_ringed_planet(img, glow, W // 2, 300, 150, t)
        draw_sigil(img, glow, W // 2, 330, 210, t * 0.12, alpha=0.5)
        ground_haze(img, 700, (150, 80, 120), 70)
        draw_traveller(img, glow, W // 2, 760, s=1.0, staff_angle=-28,
                       orb_glow=0.9 + 0.15 * math.sin(t * 1.1))
        if u > 0.35:
            a = min(1.0, (u - 0.35) / 0.4)
            title = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            td = ImageDraw.Draw(title)
            txt = "ASTRAL AGE"
            bb = td.textbbox((0, 0), txt, font=FONT_BIG)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx, ty = (W - tw) // 2, 790
            td.text((tx, ty), txt, font=FONT_BIG,
                    fill=(235, 225, 255, int(255 * a)))
            sub = "a one-minute star spell"
            bb2 = td.textbbox((0, 0), sub, font=FONT_SMALL)
            td.text(((W - (bb2[2] - bb2[0])) // 2, ty + th + 12), sub,
                    font=FONT_SMALL, fill=(180, 200, 255, int(220 * a)))
            tglow = title.filter(ImageFilter.GaussianBlur(6))
            glow.paste(Image.alpha_composite(glow.convert("RGBA"), tglow).convert("RGB"), (0, 0))
            img.paste(Image.alpha_composite(img.convert("RGBA"), title).convert("RGB"), (0, 0))

    # twinkling bright stars
    d = ImageDraw.Draw(img)
    for i in BRIGHT_IDX:
        tw = 0.55 + 0.45 * math.sin(t * STAR_SP[i] * 2.2 + STAR_PH[i])
        b = STAR_B[i] * tw
        c = [(255, 255, 255), (150, 230, 255), (255, 170, 220)][STAR_TINT[i]]
        col = tuple(int(v * b) for v in c)
        r = STAR_R[i]
        d.ellipse([STAR_X[i] - r, STAR_Y[i] - r, STAR_X[i] + r, STAR_Y[i] + r], fill=col)

    # glow pass + vignette
    img = add_glow(img, glow.filter(ImageFilter.GaussianBlur(9)), 1.0)
    arr = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    arr *= np.clip(1.0 - 0.28 * np.clip(dist - 0.75, 0, 1) ** 2, 0, 1)[:, :, None]
    return np.clip(arr, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- audio
NOTE = {"C": 261.63, "D": 293.66, "E": 329.63, "F": 349.23, "G": 392.00,
        "A": 440.00, "B": 493.88}


def freq(name, octv):
    return NOTE[name] * (2 ** (octv - 4))


def synth_audio(path):
    sr = 44100
    n = sr * DUR
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    # one chord per 10s shot: Am9, Fmaj7, Cmaj7, G6, Fmaj7, Em7
    chords = [
        [freq("A", 2), freq("C", 3), freq("E", 3), freq("G", 3), freq("B", 3)],
        [freq("F", 2), freq("A", 2), freq("C", 3), freq("E", 3)],
        [freq("C", 3), freq("E", 3), freq("G", 3), freq("B", 3)],
        [freq("G", 2), freq("B", 2), freq("D", 3), freq("E", 3)],
        [freq("F", 2), freq("A", 2), freq("C", 3), freq("E", 3)],
        [freq("E", 2), freq("G", 2), freq("B", 2), freq("D", 3)],
    ]
    for ci, chord in enumerate(chords):
        s0, s1 = ci * 10 * sr, min(n, (ci + 1) * 10 * sr)
        seg = np.arange(s1 - s0, dtype=np.float32) / sr
        env = np.minimum(1.0, seg / 2.5) * np.minimum(1.0, (10 - seg) / 3.0 + 0.15)
        env = np.clip(env, 0, 1)
        pad = np.zeros(s1 - s0, dtype=np.float32)
        for f in chord:
            pad += np.sin(2 * np.pi * f * seg)
            pad += 0.35 * np.sin(2 * np.pi * f * 2 * seg + 0.4)
            pad += 0.12 * np.sin(2 * np.pi * f * 3 * seg + 0.9)
        pad *= 0.16 * env
        # slow LFO breathing
        pad *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.08 * seg + ci)
        # sub bass on the root
        pad += 0.22 * np.sin(2 * np.pi * chord[0] / 2 * seg) * env
        out[s0:s1] += pad
    # gentle pentatonic arpeggio, one note every 0.5s
    scale = [freq("A", 4), freq("C", 5), freq("D", 5), freq("E", 5),
             freq("G", 5), freq("A", 5), freq("E", 5), freq("D", 5)]
    rng_a = np.random.default_rng(11)
    order = rng_a.permutation(len(scale))
    for k in range(0, 120):
        f = scale[order[k % len(scale)]]
        s0 = int(k * 0.5 * sr)
        L = int(0.9 * sr)
        if s0 + L > n:
            break
        seg = np.arange(L, dtype=np.float32) / sr
        env = np.exp(-seg * 2.2) * np.minimum(1.0, seg / 0.02)
        out[s0:s0 + L] += 0.10 * env * (np.sin(2 * np.pi * f * seg)
                                       + 0.3 * np.sin(2 * np.pi * f * 2 * seg))
    out /= np.max(np.abs(out)) * 1.12  # peak ~ -1 dB
    # soft stereo width: right channel slightly delayed/detuned copy
    stereo = np.stack([out, np.roll(out, 220)], axis=1)
    stereo = np.clip(stereo, -0.95, 0.95)
    pcm = (stereo * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- main
def main():
    video_raw = os.path.join(OUT_DIR, "_frames.raw")
    wav_path = os.path.join(OUT_DIR, "_audio.wav")
    video_path = os.path.join(OUT_DIR, "video.mp4")

    print("synthesising audio...", flush=True)
    synth_audio(wav_path)

    print("rendering frames -> ffmpeg...", flush=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", wav_path,
        "-vf", "scale=1080:1920:flags=lanczos",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        "-c:a", "aac", "-b:a", "160k", "-shortest",
        "-movflags", "+faststart", video_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fi in range(NFRAMES):
        frame = render_frame(fi)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if fi % 240 == 0:
            print(f"  frame {fi}/{NFRAMES} ({fi / FPS:.0f}s)", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        print("ffmpeg failed", file=sys.stderr)
        sys.exit(1)
    for p in (video_raw, wav_path):
        if os.path.exists(p):
            os.remove(p)
    print("wrote", video_path, flush=True)


if __name__ == "__main__":
    main()
