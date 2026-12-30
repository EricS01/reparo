"""Shared look for the reels: glowing letters, words on screen, scrolling code, glitches, and writing the video."""
import io, keyword, os, subprocess, time, tokenize
from functools import lru_cache
from multiprocessing import Pool
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS, W, H = 30, 1080, 1920
CODE_TOP, CODE_PX, CODE_LINE = 1375, 21, 33
FONTS = ["/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
FONT = next((f for f in FONTS if os.path.exists(f)), None)


@lru_cache(maxsize=64)
def font(px, bold=False):
    if not FONT:
        return ImageFont.load_default(px)
    return ImageFont.truetype(FONT, px, index=1 if bold and FONT.endswith(".ttc") else 0)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)


def soft(t):
    """Like ease, but with shorter pauses at the ends, so chained moves flow."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def keys(t, *pts):
    """Smooth moves between (time, value) points."""
    if t <= pts[0][0]:
        return pts[0][1]
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if t <= b:
            return lerp(x, y, soft((t - a) / (b - a)))
    return pts[-1][1]


def show(t, a, b, fade_in=.18, fade_out=.22):
    return float(np.clip((t - a) / fade_in, 0, 1) * np.clip((b - t) / fade_out, 0, 1))


def spring(u):
    """0 to 1 with a small overshoot, like a chat bubble popping in."""
    return 0. if u <= 0 else 1 - float(np.exp(-8.5 * u) * np.cos(12 * u))


ANGLES = 48


@lru_cache(maxsize=60000)
def sprite(ch, px, ang):
    """One letter at one size and angle, as a small brightness image."""
    n = int(px * 1.5) | 1
    im = Image.new("L", (n * 4, n * 4))
    ImageDraw.Draw(im).text((n * 2, n * 2), ch, font=font(px * 4), fill=255, anchor="mm", stroke_width=1, stroke_fill=255)
    im = im.rotate(-ang * 360 / ANGLES, Image.BICUBIC).resize((n, n), Image.BOX)
    return np.pad(np.asarray(im, np.float32) / 255, ((0, 1), (0, 1)))


def splat(img, x, y, px, ang, chars, rgb):
    """Adds letters to the picture. x, y are centers; ang counts in steps of 1/ANGLES turn."""
    h, w = img.shape[:2]
    spots, amps, owner = [], [], []
    for s in np.unique(px):
        idx = np.flatnonzero(px == s)
        S = np.stack([sprite(chars[i], int(s), int(ang[i])) for i in idx])
        n = S.shape[1]
        fx, fy = x[idx] - n / 2, y[idx] - n / 2
        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = (fx - ix)[:, None, None].astype(np.float32), (fy - iy)[:, None, None].astype(np.float32)
        S = S * (1 - ax) + np.roll(S, 1, 2) * ax      # sub-pixel placement keeps slow motion smooth
        S = S * (1 - ay) + np.roll(S, 1, 1) * ay
        X, Y = np.broadcast_arrays(ix[:, None, None] + np.arange(n)[None, None], iy[:, None, None] + np.arange(n)[None, :, None])
        ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h) & (S > .004)
        spots.append((Y * w + X)[ok]); amps.append(S[ok])
        owner.append(np.broadcast_to(idx[:, None, None], S.shape)[ok])
    if spots:
        pour(img, np.concatenate(spots), np.concatenate(amps), rgb[np.concatenate(owner)])


def dots(img, x, y, rgb):
    """Letters too small to read, as soft points."""
    h, w = img.shape[:2]
    ix, iy = np.floor(x - .5).astype(int), np.floor(y - .5).astype(int)
    ax, ay = x - .5 - ix, y - .5 - iy
    for dx, dy, a in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
        X, Y = ix + dx, iy + dy
        ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
        pour(img, (Y * w + X)[ok], a[ok], rgb[ok])


def pour(img, at, amp, rgb):
    h, w = img.shape[:2]
    for c in range(3):
        img[..., c] += np.bincount(at, amp * rgb[:, c], w * h).astype(np.float32).reshape(h, w)


@lru_cache(maxsize=256)
def line(text, px, bold, w, h, cy, reveal=99.):
    f = font(px, bold)
    im = Image.new("L", (w, h))
    d, x, parts = ImageDraw.Draw(im), (w - f.getlength(text)) / 2, text.split(" ")
    for i, part in enumerate(parts):
        a = float(np.clip(reveal - i, 0, 1))
        d.text((x, cy), part, font=f, fill=int(255 * a), anchor="lm")
        x += f.getlength(part + " ")
    return np.asarray(im, np.float32)[..., None] / 255


def put(img, text, cy, px, rgb, alpha, s, bold=True, reveal=99.):
    if alpha > .004:
        img += line(text, int(px * s), bold, img.shape[1], img.shape[0], int(cy * s), round(reveal, 2)) * np.float32(rgb) * alpha


def code_strip(src, look, s):
    """Real source code, drawn once as a strip that wraps around. look: colors for plain, dim, text, word."""
    plain, dim, text, word = (np.array(c, float) for c in look)
    rows = src.count("\n") + 2
    f = font(int(CODE_PX * s))
    cw = f.getlength("0")
    im = Image.new("RGB", (int(W * s) // 2 * 2, int(CODE_LINE * s * rows)))
    d, left = ImageDraw.Draw(im), 118 * s
    for i in range(rows - 2):
        d.text((92 * s, (i + .5) * CODE_LINE * s), str(i + 1), font=f, fill=tuple(int(c) for c in dim), anchor="rm")
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if not tok.string.strip():
            continue
        c = (dim * 1.5 if tok.type == tokenize.COMMENT or tok.string.startswith('"""') else text if tok.type == tokenize.STRING else
             word if keyword.iskeyword(tok.string) else lerp(plain, text, .5) if tok.type == tokenize.NUMBER else
             plain if tok.type == tokenize.NAME else plain * .75)
        for i, part in enumerate(tok.string.split("\n")):
            d.text((left + (0 if i else tok.start[1]) * cw, (tok.start[0] - .5 + i) * CODE_LINE * s), part, font=f, fill=tuple(int(min(v, 255)) for v in c), anchor="lm")
    return np.asarray(im, np.float32) / 255


def code_panel(img, strip, lap, s):
    """Scrolls the strip along the bottom; lap goes 0 to 1 over one loop."""
    h, w = img.shape[:2]
    top, L = int(CODE_TOP * s), len(strip)
    n = h - top
    at = (lap * L - 95 * s) % L
    i = int(at)
    fr = at - i
    view = strip[(np.arange(n + 1) + i) % L]
    view = view[:-1] * (1 - fr) + view[1:] * fr
    y, x = np.arange(n) / n, np.arange(w) / w
    fade = np.clip(y / .14, 0, 1) * np.clip((1 - y) / .3, 0, 1)
    bright = .46 + .5 * np.exp(-((y - .3) / .09) ** 2)
    img[top:] += view * (fade * bright)[:, None, None].astype(np.float32) * np.clip((.985 - x) / .12, 0, 1)[None, :, None].astype(np.float32)


def ramp(v, dark, main, light):
    """Brightness 0 to 1.6 into a color, from shadow to highlight."""
    v = np.clip(v, 0, 1.6)[:, None]
    return np.where(v < .6, lerp(dark, main, v / .6), lerp(main, light, np.clip((v - .6) / .75, 0, 1))) * (.22 + 1.05 * v)


def letters(img, p, rgb, size, chars, s, far=3., mid=.365, hide=.06, tip=None):
    """Draws a letter at every 3D point. x and y run about -1 to 1, z points at the viewer.

    Letters behind a nearer surface are dimmed (hide = how far behind, 0 turns it off). tip = a second point to aim each letter at.
    """
    h, w = img.shape[:2]
    half = w / 2
    spot = lambda q: (half + q[:, 0] * far / np.maximum(far - q[:, 2], .05) * half, mid * h - q[:, 1] * far / np.maximum(far - q[:, 2], .05) * half)
    x, y = spot(p)
    px = size * far / np.maximum(far - p[:, 2], .05) * s
    a = np.clip((1335 - y / s) / 110, 0, 1) * np.clip((120 * s - px) / (60 * s), 0, 1)       # clear of the code, and nothing huge
    if hide:
        c = 9 * s
        gw, gh = int(w / c) + 3, int(h / c) + 3
        at = np.clip((y / c).astype(int) + 1, 0, gh - 1) * gw + np.clip((x / c).astype(int) + 1, 0, gw - 1)
        front = np.full(gw * gh, -99., np.float32)
        np.maximum.at(front, at, p[:, 2].astype(np.float32))
        front = cv2.dilate(front.reshape(gh, gw), np.ones((3, 3), np.uint8)).ravel()
        a = a * np.where(p[:, 2] < front[at] - hide, .05, 1.)
    on = np.flatnonzero((a > .012) & (x > -60) & (x < w + 60) & (y > -60) & (y < h) & (p[:, 2] < far - .05))
    col = (rgb[on] * a[on, None]).astype(np.float32)
    ang = np.zeros(len(on), int)
    if tip is not None:
        x2, y2 = spot(tip[on])
        ang = np.round(np.degrees(np.arctan2(y2 - y[on], x2 - x[on])) / 360 * ANGLES).astype(int) % ANGLES
    tiny = px[on] < 5.5
    dots(img, x[on][tiny], y[on][tiny], (col[tiny] * (.30 * px[on][tiny] ** 2)[:, None]).astype(np.float32))
    big = np.flatnonzero(~tiny)
    if len(big):
        splat(img, x[on][big], y[on][big], np.round(px[on][big]).astype(int), ang[big], [chars[i] for i in on[big]], col[big])


def shade_behind(img, amount, s, cy=316, tall=118):
    """Darkens the picture behind the words so they stay readable."""
    if amount > 0:
        yy = (np.arange(img.shape[0]) / s - cy) / tall
        img *= (1 - .86 * amount * np.exp(-yy ** 4))[:, None, None].astype(np.float32)


def glitch(img, k, seed, s):
    """Slides strips sideways and pulls the colors apart. k = 0 to 1. Call it before drawing words."""
    if k <= 0:
        return
    rng, end = np.random.default_rng(seed), int(1335 * s)
    for _ in range(int(4 + 12 * k)):
        y = int(rng.random() * end)
        y2 = min(y + int((6 + 80 * rng.random() ** 2) * s) + 1, end)
        img[y:y2] = np.roll(img[y:y2], int(rng.normal() * 48 * k * s), 1) * (1 + .5 * k * rng.random())
    gap = int(round((4 + 11 * k) * s))
    img[:end, :, 0] = np.roll(img[:end, :, 0], gap, 1)
    img[:end, :, 2] = np.roll(img[:end, :, 2], -gap, 1)


def finish(img, s, gain, seed):
    """Bloom, tone curve and a little noise against banding."""
    h, w = img.shape[:2]
    small = cv2.resize(np.minimum(img, 2.5), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = np.zeros_like(img)
    for sig, amt in ((1.6, .60), (5, .55), (16, .55), (48, .62)):
        glow += amt * cv2.resize(cv2.GaussianBlur(small, (0, 0), sig * s), (w, h), interpolation=cv2.INTER_LINEAR)
    img = 1 - np.exp(-1.35 * (img * 1.15 + glow * gain))
    noise = np.random.default_rng(seed).random((h, w, 1), np.float32) - .5
    return np.clip(img * 255 + noise, 0, 255).astype(np.uint8)


def write_video(out, n, s, init, work):
    w, h, t0 = int(W * s) // 2 * 2, int(H * s) // 2 * 2, time.time()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(max(1, min(8, (os.cpu_count() or 2) - 1)), init, (s,)) as pool:
        for b in pool.imap(work, range(n), chunksize=2):
            ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg could not write the video.")
    print(f"Saved {out} ({n / FPS:.1f}s, rendered in {time.time() - t0:.0f}s)")


def check(path):
    """Measures the loop: the jump from the last frame to the first should match the frames around it. Drafts get more slack: compression shows more at half size."""
    c, f = cv2.VideoCapture(path), []
    while True:
        ok, x = c.read()
        if not ok:
            break
        f.append(cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA).astype(np.float32))
    f = np.array(f)
    d = np.abs(np.roll(f, -1, 0) - f)[:, 110:330].mean((1, 2, 3))
    usual = np.array([np.median(np.roll(d, 4 - i)[:9]) for i in range(len(d))]) + .01
    near = max(d[-2], d[0])
    print(f"Loop: {'good' if d[-1] < near * 1.3 + (.6 if "draft" in path else .2) else 'VISIBLE SEAM'} (last to first {d[-1]:.1f}, neighbours {d[-2]:.1f} and {d[0]:.1f})")
    print("Sudden jumps at:", [f"{i / FPS:.2f}s" for i in np.flatnonzero(d / usual > 1.5)] or "none")


def export(path, cover_at=0.):
    """Overview sheet, and for a full render also the upload copy and the cover, all at once."""
    base, quiet = path[:-4], ["ffmpeg", "-y", "-loglevel", "error"]
    n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
    jobs = [quiet + ["-i", path, "-vf", f"fps={24 * FPS / n:.4f},scale=216:-1,tile=12x2", "-frames:v", "1", base + "-sheet.png"]]
    if not base.endswith("draft"):
        jobs += [quiet + ["-i", path, "-c:v", "libx264", "-crf", "23", "-preset", "medium", "-threads", "4", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                          "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "copy", "-movflags", "+faststart", base + "-instagram.mp4"],
                 quiet + ["-ss", str(cover_at), "-i", path, "-frames:v", "1", base + "-cover.png"]]
    running = [subprocess.Popen(j) for j in jobs]
    check(path)
    if any(r.wait() for r in running):
        raise SystemExit("ffmpeg could not export a file.")
