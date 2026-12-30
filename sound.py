"""Sound effects for the reel, made from scratch and timed from reel.py.

    python sound.py out/reel.mp4      adds the sound to a video (reel.py already does this by itself)

Every sound wraps around the end of the video, so it loops as cleanly as the picture does.
"""
import os, subprocess, sys, tempfile, wave
import numpy as np
from reel import BACK, CTA_STARTS, FPS, HITS, LAST, SNAP, T, WIRE, Scene

SR = 48000
N = round(T * SR)
t = np.arange(N) / SR
HZ = np.fft.rfftfreq(N, 1 / SR)
SCALE = 329.63 * 2 ** (np.array([0, 3, 5, 7, 10]) / 12)          # E minor, five notes, so nothing can clash
note = lambda k: SCALE[k % 5] * 2 ** (k // 5)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
since = lambda at: (t - at + T / 2) % T - T / 2                  # seconds from a moment, around the loop


# ───────────── building blocks ─────────────
def noise(lo, hi, seed):
    """Hiss between two pitches, with no start or end."""
    r = np.random.default_rng(seed)
    edge = np.exp(-np.maximum(np.log2(np.maximum(lo / np.maximum(HZ, 1), HZ / hi)), 0) ** 2 * 6)
    x = np.fft.irfft(edge * (r.normal(size=len(HZ)) + 1j * r.normal(size=len(HZ))) / np.sqrt(np.maximum(HZ, 20)), N)
    return x / x.std()


def sweep(center, seed, width=.75):
    """Hiss whose pitch follows a curve."""
    mids = 110 * 2 ** np.arange(0, 6.6, .6)
    return sum(noise(f / 1.25, f * 1.25, seed + i) * np.exp(-.5 * (np.log2(f / center) / width) ** 2) for i, f in enumerate(mids))


def echo(x, ir):
    return np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir, N), N)


def hump(at, before, after):
    d = since(at)
    return np.exp(-(d / np.where(d < 0, before, after)) ** 2)


def between(a, b, rise, fall):
    return smooth((t - a) / rise + .5) * (1 - smooth((t - b) / fall + .5))


def glass(f, ring, r):
    """One small ting: the pitches of a struck piece of glass, the high ones dying first."""
    s = np.arange(int(SR * min(ring * 6, 3))) / SR
    x = sum(a * np.sin(2 * np.pi * f * m * s + r.random() * 6) * np.exp(-s * m ** .8 / ring) for m, a in ((1, 1), (2.32, .5), (4.25, .28)) if f * m < 16000)
    return x * np.minimum(s * 2500, 1)


def drop(out, at, x, pan, gain):
    """Adds one sound at a moment. pan runs from -1 (left) to 1 (right)."""
    i = (round(at * SR) + np.arange(len(x))) % N
    out[0, i] += x * gain * np.sqrt((1 - pan) / 2)
    out[1, i] += x * gain * np.sqrt((1 + pan) / 2)


def thump(at, low, drop_hz, ring):
    s = np.maximum(since(at), 0)
    return np.tanh(2.4 * np.sin(2 * np.pi * (low * s + drop_hz * .04 * (1 - np.exp(-s / .04))))) * np.exp(-s / ring) * (since(at) >= 0)


# ───────────── the sounds, each one left and right ─────────────
def crack(sc):
    """Small ticks, one for every bit of crack that runs. It starts just before the loop and speeds up."""
    r, out = np.random.default_rng(1), np.zeros((2, N))
    at = np.arange(T - .7, T + SNAP, .001)
    run = np.maximum.accumulate([sc.front(x % T) for x in at])
    for u in (np.arange(64) + r.random(64)) / 64:
        when = np.interp(u * run[-1], run + 1e-6 * np.arange(len(run)), at)
        tick = glass(r.uniform(1900, 5200), r.uniform(.012, .035), r)
        tick[:240] += r.normal(size=240) * np.exp(-np.arange(240) / 50) * 1.2
        drop(out, when, tick, r.uniform(-.1, .8), (.10 + .16 * u) * r.uniform(.5, 1))
    return out


def glitches(sc):
    """A burst of broken digital noise on every picture glitch, changing on every frame."""
    r, out = np.random.default_rng(12), np.zeros((2, N))
    for at, wide, k in HITS:
        for n in (n for n in range(round(T * FPS)) if abs(n / FPS - at) < wide):
            m = int(SR / FPS * r.uniform(.45, .95))
            s = np.arange(m) / SR
            tone = np.sign(np.sin(2 * np.pi * r.choice([420, 730, 1180, 1900, 2700]) * s)) * (np.sin(2 * np.pi * r.choice([60, 90, 120]) * s) > 0)
            dirt = np.repeat(r.normal(size=m // 9 + 1), 9)[:m]
            drop(out, n / FPS, (.6 * tone + .4 * dirt) * np.minimum(1, np.minimum(s, s[::-1]) * 1200), r.uniform(-.5, .5), .11 * k)
    return out


def shatter(sc):
    """A breath in, the hit, then glass raining down and thinning out."""
    r, s, on = np.random.default_rng(2), np.maximum(since(SNAP), 0), since(SNAP) >= 0
    suck = np.exp(np.minimum(since(SNAP) + .02, 0) / .07) * (since(SNAP) < -.02) * (since(SNAP) > -.45)
    out = np.array([.50 * thump(SNAP, 44, 150, .20) + on * (.34 * noise(900, 9000, 30 + i) * np.exp(-s / .035) + .15 * noise(2600, 12000, 32 + i) * np.exp(-s / .20))
                    + .05 * noise(500, 5000, 34 + i) * suck for i in range(2)])
    for _ in range(95):
        late = min(r.exponential(.22), 1.5)
        drop(out, SNAP + late, glass(r.uniform(1500, 6800), r.uniform(.03, .16), r), r.uniform(-.95, .95), .17 * np.exp(-late / .55) * r.uniform(.3, 1))
    return out


def hang(sc):
    """Time slows: the air drops away and a few shards catch the light."""
    r = np.random.default_rng(3)
    fall = np.clip(since(SNAP) / 1.1, 0, 1)
    out = np.array([.085 * sweep(1500 * 2 ** (-3.2 * fall), 40 + 20 * i) * hump(SNAP + .28, .16, .55) for i in range(2)])
    for when, k in zip(SNAP + (BACK - SNAP) * np.array([.24, .42, .58, .76]), (12, 10, 14, 11)):
        drop(out, when, glass(note(k), .38, r), r.uniform(-.8, .8), .050)
    return out


def rewind(sc):
    """Everything rushes backwards, rising until the last piece lands."""
    u = np.clip((t - BACK + .85) / (LAST - BACK + .85), 0, 1)
    here = (.10 * smooth(u * 5) + .90 * u ** 2) * smooth((LAST - .035 - t) / .012)                # a blink of silence before the scar
    swirl = 2 * np.pi * np.cumsum(2 + 5 * u) / SR
    return np.array([.125 * sweep(260 * 2 ** (3.6 * u), 80 + 20 * i) * here * (1 + .45 * np.sin(swirl + np.pi * i)) for i in range(2)])


def clicks(sc):
    """Every piece makes its own note as it lands, climbing the scale. Big pieces are louder, wire is lower."""
    r, out = np.random.default_rng(4), np.zeros((2, N))
    size = np.bincount(sc.id, minlength=sc.pieces)
    wire = np.bincount(sc.id, sc.kind == WIRE, sc.pieces) > 0
    order = np.argsort(sc.back[:-5])
    for rank, k in enumerate(order):
        if size[k]:
            f = note(5 + int(11 * rank / len(order)) + r.integers(0, 2) - 5 * wire[k])
            x = glass(f, .20 if wire[k] else .13, r)
            x[:160] += r.normal(size=160) * np.exp(-np.arange(160) / 35) * .7
            drop(out, sc.back[k], x, np.clip(sc.home[k, 0], -.9, .9), .066 * min(size[k] / 60, 1.6) ** .5 * smooth((sc.back[k] - BACK + .4) / .9 + .25))
    for j, when in enumerate(np.sort(sc.back[-5:])[:-1]):             # the scar runs up to the hit
        drop(out, when, glass(note(13 + j), .06, r), .1, .045 + .015 * j)
    return out


def scar(sc):
    """The last click: a deep hit, a snap of electricity, a bright chord, and sparks dying out."""
    r, s, on = np.random.default_rng(5), np.maximum(since(LAST), 0), since(LAST) >= 0
    spit = np.repeat(r.random(N // 260 + 1) > .45, 260)[:N]
    out = np.array([.58 * thump(LAST, 41.2, 165, .26) + on * (.40 * noise(600, 7000, 50 + i) * np.exp(-s / .045) + .34 * noise(1100, 8000, 52 + i) * spit * np.exp(-s / .16)) for i in range(2)])
    for k, pan in ((5, -.3), (8, .3), (10, -.6), (11, .6), (13, 0)):
        drop(out, LAST, glass(note(k), .85, r), pan, .20)
    for _ in range(45):
        late = r.exponential(.42)
        drop(out, LAST + .06 + late, r.normal(size=130) * np.exp(-np.arange(130) / 28), r.uniform(-.9, .9), .10 * np.exp(-late / .6) * r.uniform(.3, 1))
    return out


def gleam(sc):
    """A thin shine as the light passes over the mended glass."""
    return np.array([.020 * noise(4200, 10500, 60 + i) * hump(LAST + .75 + .12 * i, .30, .45) for i in range(2)])


def word(sc):
    """Two soft notes when the last line of text comes up."""
    r, out = np.random.default_rng(6), np.zeros((2, N))
    drop(out, CTA_STARTS + .08, glass(note(8), .30, r), -.3, .040)
    drop(out, CTA_STARTS + .20, glass(note(10), .45, r), .3, .046)
    return out


def room(sc):
    """A quiet low hum. It carries the loop from the last frame into the first and drops out when time slows."""
    here = 1 - .85 * smooth((t - SNAP) / .1) * (1 - smooth((t - LAST - .4) / 1.8))
    f = lambda hz: 2 * np.pi * round(hz * T) / T * t
    return np.array([here * (.030 * np.sin(f(82.4)) + .026 * np.sin(f(164.8 + d)) + .014 * np.sin(f(247 - d)) + .012 * np.sin(f(329.6 + d)) + .009 * noise(250, 1100, 70 + i)) for i, d in enumerate((0, .6))])


# ───────────── the mix ─────────────
def hall(x, seed):
    s = np.arange(int(SR * 2)) / SR
    ir = np.random.default_rng(seed).normal(size=len(s)) * np.exp(-s / .38) * np.minimum(s * 80, 1)
    return echo(np.fft.irfft(np.fft.rfft(x) * np.exp(-(HZ / 3800) ** 2) * (1 - np.exp(-(HZ / 160) ** 2)), N), ir / np.sqrt((ir ** 2).sum()))


WET = {"crack": .10, "glitches": .10, "shatter": .28, "hang": .55, "rewind": .25, "clicks": .35, "scar": .32, "gleam": .30, "word": .5, "room": 0}


def mix(parts):
    out = np.array([sum(p[i] for p in parts.values()) + hall(sum(WET[k] * p[i] for k, p in parts.items()), 400 + i) for i in range(2)])
    out = np.fft.irfft(np.fft.rfft(out) * (1 - np.exp(-(HZ / 34) ** 4)), N)          # nothing below what speakers can play
    return np.tanh(out * 1.15) * .84


def make():
    sc = Scene()
    return {f.__name__: f(sc) for f in (crack, glitches, shatter, hang, rewind, clicks, scar, gleam, word, room)}


def save(path, x):
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x.T, -1, 1) * 32767).astype("<i2").tobytes())


def add(video):
    with tempfile.TemporaryDirectory() as d:
        save(d + "/sound.wav", mix(make()))
        new = os.path.splitext(video)[0] + ".sound.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", d + "/sound.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", new], check=True)
    os.replace(new, video)
    print("Added sound to", video)


if __name__ == "__main__":
    add(sys.argv[1])
