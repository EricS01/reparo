"""Round glasses made of letters shatter, hang in the air, and put themselves back together.

    python reel.py --still 0 2.5     pictures at those seconds, side by side
    python reel.py --draft           half size, for checking movement
    python reel.py                   full 1080x1920 video, upload copy, cover and loop check

Everything lands in out/.
"""
import argparse, inspect, os
from multiprocessing import Pool
import cv2
import numpy as np
import glow as g
from glow import FPS, H, W, keys, lerp, show

T = 6.0                        # seconds; every movement has to be back where it started by then
HOOK = ("next episode isn't till sunday", "so I coded this")
CTA = ("comment REPARO", "and I'll send you the code")
HOOK_ENDS, CTA_STARTS, COVER_AT = 2.0, 3.85, 0.
HANDLE = "@ericsamuel.dev"
rgb = lambda *c: np.float32(c)
DEEP, MAIN, LIGHT, ACCENT = rgb(.34, .09, .01), rgb(1, .56, .07), rgb(1, .93, .72), rgb(1, .07, .10)
GLASS_DIM, GLASS_LIT = rgb(.17, .055, .34), rgb(.55, .34, 1)

R, GAP, LOW = .355, .455, -.47                 # lens size, how far each lens sits from the middle, how low the glasses hang
HIT = np.array([.52, .06, 0])                  # where the crack starts
SNAP, BACK, LAST = .9, 2.25, 3.75               # it breaks, the first piece returns, the scar clicks in
HITS = ((.45, .02, .25), (SNAP + .05, .08, .9), (LAST + .04, .06, .5))      # glitches: when, how long, how strong
WIRE, ARM, GLASS, CRACK, SCAR, SCAR_EDGE = range(6)
RUNG = 8.8                                     # letter size that also marks the cracks between two rays
BOLT = [(.20, .50), (-.20, -.02), (.02, .03), (-.13, -.50), (.25, .13), (.03, .08), (.34, .47)]


class Scene:
    """Round wire glasses and a lightning scar, cut into pieces that fly apart and find their way back."""

    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.parts, self.pieces = [], 0
        for side in (-1, 1):
            self.lens(np.array([side * GAP, 0, 0]), side)
        self.wires()
        self.scar()
        cat = lambda k: np.concatenate([q[k] for q in self.parts])
        self.p, self.n, self.tip, self.kind, self.id, self.size = (cat(k) for k in range(6))
        self.chars = [c for q in self.parts for c in q[6]]
        self.flights()

    def add(self, p, n, tip, kind, ids, size):
        word = "REPARO " if kind != SCAR else "BUG "
        k = np.arange(len(p))
        self.parts.append((p, np.broadcast_to(n, p.shape), tip, np.full(len(p), kind), self.pieces + ids, np.broadcast_to(np.float64(size), len(p)), [word[i % len(word)] for i in k]))

    def lens(self, c, side):
        """Glass with cracks spreading from one point, the way a real lens breaks."""
        hit = HIT - c if side > 0 else np.array([.13, .10, 0])
        m = 11
        rays = np.sort(np.linspace(0, 2 * np.pi, m, False) + self.rng.normal(0, .13, m)) + .2
        rungs = np.sort(np.array([.10, .27]) * self.rng.uniform(.62, 1.45, (m, 2)), 1)          # every wedge breaks at its own distance
        rungs[::3, 0] = 0                                                                      # and some run all the way in as long spikes
        lean = self.rng.uniform(-.45, .45, (m, 2))

        def split(q):
            """Which shard a point of the lens is in, and how close it is to a crack."""
            d = q - hit[:2]
            r, a = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
            a = (a + .10 * np.sin(r * 19 + 1) * r / R - rays[0]) % (2 * np.pi) + rays[0]            # rays wander a little
            w = np.searchsorted(rays, a, "right") - 1
            lo, hi = rays[w], np.r_[rays[1:], rays[0] + 2 * np.pi][w]
            across = np.minimum(a - lo, hi - a) * r
            cut = rungs[w] * (1 + lean[w] * ((a - lo) / (hi - lo) - .5)[:, None])
            rung = np.where(cut > 0, np.abs(r[:, None] - cut), 9).min(1)
            return w * 3 + (r[:, None] > cut).sum(1), np.minimum(across, rung), rung < across

        near, own = (lambda q: split(q)[1]), (lambda q: split(q)[0])
        x, y = np.meshgrid(np.arange(-R, R, .0205), np.arange(R, -R, -.029))
        q = np.stack([x.ravel(), y.ravel()], 1)
        q = q[np.hypot(*q.T) < R - .03]
        lift = lambda q: np.c_[q, .035 * (1 - (q ** 2).sum(1) / R ** 2)] + c        # a real lens bulges a little
        face = np.array([0, 0, 1.])
        self.add(lift(q), face, lift(q + [.02, 0]), GLASS, own(q), 11)
        e = self.rng.uniform(-R, R, (260000, 2))
        e = e[np.hypot(*e.T) < R - .02]
        e = e[near(e) < .0045]
        _, one = np.unique(np.floor(e / .0105).astype(int) @ [1, 1000], return_index=True)
        e = e[one]
        self.add(lift(e), face, lift(e + [.02, 0]), CRACK, own(e), np.where(split(e)[2], RUNG, 9.))
        self.pieces += m * 3

    def tube(self, path, thick, cuts, size=11, kind=WIRE):
        """Letters wrapped around a bent wire. cuts = where it snaps, from 0 to 1 along its length."""
        step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        m, around = int(step[-1] / .0175), max(6, int(2 * np.pi * thick / .0165))
        u = np.linspace(0, step[-1], m)
        q = np.stack([np.interp(u, step, path[:, k]) for k in range(3)], 1)
        go = np.gradient(q, axis=0); go /= np.linalg.norm(go, axis=1)[:, None]
        out = np.cross(go, [0, 0, 1.]) if abs(go[:, 2]).max() < .5 else np.cross(go, [0, 1., 0])
        out /= np.linalg.norm(out, axis=1)[:, None]
        up, a = np.cross(go, out), np.arange(around) * 2 * np.pi / around
        n = out[None] * np.cos(a)[:, None, None] + up[None] * np.sin(a)[:, None, None]
        p, ids = q[None] + n * thick, np.digitize(u / step[-1], cuts)
        self.add(p.reshape(-1, 3), n.reshape(-1, 3), (p + go[None] * .02).reshape(-1, 3), kind, np.tile(ids, around), size)
        self.pieces += len(cuts) + 1

    def wires(self):
        for side in (-1, 1):
            a = np.linspace(0, 2 * np.pi, 400) + .6
            self.tube(np.stack([side * GAP + R * np.cos(a), R * np.sin(a), 0 * a], 1), .031, np.sort(np.linspace(.13, .87, 6) + self.rng.normal(0, .03, 6)))
            x0 = side * (GAP + R)
            self.tube(np.array([[x0 + side * .005, .07, .0], [x0 + side * .085, .075, -.01]]), .036, [])                       # hinge
            z = np.linspace(0, 1, 60)
            self.tube(np.stack([x0 + side * (.085 + .02 * z), .075 - .30 * np.clip((z - .72) / .28, 0, 1) ** 1.6, -.02 - 1.15 * z], 1), .017, [.5], 10, ARM)
        x = np.linspace(-1, 1, 60)
        self.tube(np.stack([x * (GAP - R + .012), .075 + .085 * (1 - np.abs(x) ** 2.6), .05 * (1 - x ** 2)], 1), .027, [.55])       # the arched bridge

    def scar(self):
        shape = np.array(BOLT) * [.60, .58] + [.09, .665]
        px = (shape * 1000 + 2000).astype(np.int32)
        inside = lambda q, m: np.array([cv2.pointPolygonTest(px.astype(np.float32), (float(x * 1000 + 2000), float(y * 1000 + 2000)), True) for x, y in q]) > m
        x, y = np.meshgrid(np.arange(-.4, .7, .0195), np.arange(1.1, .2, -.025))
        q = np.stack([x.ravel(), y.ravel()], 1)
        q = q[inside(q, 9)]
        seeds = shape.min(0) + (shape.max(0) - shape.min(0)) * np.array([[.75, .9], [.45, .68], [.6, .45], [.4, .25], [.2, .05]])
        own = lambda q: np.linalg.norm(q[:, None] - seeds[None], axis=2).argmin(1)
        flat = lambda q: np.c_[q, 0 * q[:, 0] + .03]
        self.add(flat(q), np.array([0, 0, 1.]), flat(q + [.02, 0]), SCAR, own(q), 11)
        loop = np.r_[shape, shape[:1]]
        e = np.concatenate([lerp(a, b, np.arange(0, 1, .014 / np.linalg.norm(b - a))[:, None]) for a, b in zip(loop, loop[1:])])
        self.add(flat(e), np.array([0, 0, 1.]), flat(np.roll(e, -1, 0)), SCAR_EDGE, own(e), 12)
        self.pieces += 5

    def flights(self):
        """Where each piece hangs, how it spins, and when it clicks back."""
        K, rng = self.pieces, self.rng
        count = np.maximum(np.bincount(self.id, minlength=K), 1)
        self.home = np.stack([np.bincount(self.id, self.p[:, k], K) for k in range(3)], 1) / count[:, None]
        away = self.home - HIT
        reach = np.linalg.norm(away[:, :2], axis=1)
        self.fly = away * [.42, .62, .2] + rng.normal(0, .085, (K, 3)) + np.c_[0 * reach, 0 * reach, rng.uniform(-.7, .95, K)]
        self.spin = rng.normal(0, 1, (K, 3)); self.spin /= np.linalg.norm(self.spin, axis=1)[:, None]
        self.turn = rng.uniform(.7, 1.9, K) * rng.choice([-1, 1], K)
        self.back = BACK + 1.15 * np.clip(reach / reach.max() + rng.normal(0, .12, K), 0, 1)
        self.back[-5:] = LAST - .06 * np.arange(5)[::-1]                    # the scar is the final click
        self.fly[-5:] = np.stack([[.62, .30, -.34, .46, -.40], [-.06, .02, -.04, .10, .12], [.3, .7, .5, .1, .8]], 1)
        d = self.p - HIT
        a = np.arctan2(d[:, 1], d[:, 0])
        self.edge = np.hypot(d[:, 0], d[:, 1]) * np.where(self.size == RUNG, 1.5, 1 + .30 * np.sin(3 * a + 1) + .20 * np.sin(7 * a))       # rays run ahead, rungs join them later
        pick = rng.choice(np.flatnonzero(np.isin(self.kind, (CRACK, WIRE))), 900)
        self.dust, way = self.p[pick], self.p[pick] - HIT
        self.throw = way * rng.uniform(.2, 1.5, (900, 1)) + rng.normal(0, .22, (900, 3)) + np.c_[np.zeros((900, 2)), rng.uniform(-.6, 1.2, 900)]
        self.due = BACK + .1 + 1.3 * rng.random(900)
        self.bits = rng.choice(np.flatnonzero(np.isin(self.kind, (SCAR_EDGE, WIRE))), 900)

    def reparo(self, t):
        """Shatter, hang, rewind. Every piece remembers exactly where it belongs."""
        burst = (1 - np.exp(-5.5 * max(t - SNAP, 0))) * (.86 + .05 * max(t - SNAP, 0))
        home = np.clip((t - self.back + .8) / .8, 0, 1) ** 2.6
        apart, swirl = burst * (1 - home), 1.5 * home
        a = self.turn * apart * (1 + .30 * max(t - SNAP, 0))
        x, y, z = self.spin.T
        c, s, o = np.cos(a), np.sin(a), 1 - np.cos(a)
        spin = np.stack([c + x * x * o, x * y * o - z * s, x * z * o + y * s, y * x * o + z * s, c + y * y * o, y * z * o - x * s, z * x * o - y * s, z * y * o + x * s, c + z * z * o], 1).reshape(-1, 3, 3)
        f = self.fly * apart[:, None]
        move = np.stack([f[:, 0] * np.cos(swirl) - f[:, 1] * np.sin(swirl), f[:, 0] * np.sin(swirl) + f[:, 1] * np.cos(swirl), f[:, 2]], 1)
        put = lambda q: np.einsum("nij,nj->ni", spin[self.id], q - self.home[self.id]) + self.home[self.id] + move[self.id]
        return put(self.p), np.einsum("nij,nj->ni", spin[self.id], self.n), put(self.tip), apart

    def front(self, t):
        """How far the cracks have run. They start just before the loop."""
        return keys(t + T if t < SNAP + .02 else t, (T - .7, 0.), (T, .20), (T + .3, .26), (T + SNAP - .12, 1.5), (T + SNAP, 1.6))

    def sparks(self, t):
        """Glass dust: thrown out white, hangs dark, then spirals home as gold."""
        out = (1 - np.exp(-4 * max(t - SNAP, 0))) * (.9 + .06 * max(t - SNAP, 0))
        home = np.clip((t - self.due + 1.3) / 1.3, 0, 1)
        far, turn = out * (1 - home ** 2), 3.4 * home ** 1.5
        f = self.throw * far[:, None]
        p = self.dust + np.stack([f[:, 0] * np.cos(turn) - f[:, 1] * np.sin(turn), f[:, 0] * np.sin(turn) + f[:, 1] * np.cos(turn), f[:, 2]], 1)
        alive = (t > SNAP) * (t < self.due)
        wink = .5 + .5 * np.sin(t * 7 + np.arange(len(p)) * 2.4)
        rgb = (LIGHT * np.exp(-(max(t - SNAP, 0)) / .5) + GLASS_LIT * .30 * wink[:, None]) * (1 - home)[:, None] + MAIN * (1.7 * np.sin(np.pi * np.clip(home, 0, 1)) ** .7)[:, None]
        since = t - LAST
        if since > 0:                                          # the last click throws a few sparks that fall
            v = self.throw * [1.1, .9, .8]
            p = self.p[self.bits] + v * (1 - np.exp(-3 * since)) - np.array([0, .55, 0]) * since ** 2
            return p, MAIN * (1.6 * np.exp(-since / .55) * (.4 + .6 * wink) * (np.arange(len(p)) % 3 == 0))[:, None]
        return p, rgb * alive[:, None]

    def view(self, q, t, move=True):
        yaw, tilt = np.radians(keys(t, (0, -11), (SNAP, -12), (BACK - .1, 7), (LAST + .1, -12), ((LAST + T) / 2 + .05, 6), (T, -11))), np.radians(1.5 + 1.5 * np.cos(2 * np.pi * t / T))
        c, n = np.cos(yaw), np.sin(yaw)
        q = np.stack([c * q[:, 0] + n * q[:, 2], q[:, 1], c * q[:, 2] - n * q[:, 0]], 1)
        c, n = np.cos(tilt), np.sin(tilt)
        return np.stack([q[:, 0], c * q[:, 1] - n * q[:, 2], n * q[:, 1] + c * q[:, 2]], 1) + (np.array([0, LOW + .012 * np.sin(4 * np.pi * t / T), 0]) if move else 0)

    def draw(self, img, t, s):
        p, n, tip, apart = self.reparo(t)
        p, n, tip = self.view(p, t), self.view(n, t, False), self.view(tip, t)
        k, loose = self.kind, np.clip(apart * 3, 0, 1)[self.id]
        click = np.where(t > self.back, np.exp(-(t - self.back) / .22), 0)[self.id]
        healed = np.where(t > self.back, np.exp(-(t - self.back) / .5), 0)[self.id]
        light = np.array([-.45, .62, .64])
        lit = np.clip(n @ light, 0, 1)
        shine = np.clip(2 * lit * n[:, 2] - light[2], 0, 1) ** 9

        sweep = np.exp(-(((p[:, 0] * .8 + (p[:, 1] - LOW) * .6) - (-1.2 + 2.6 * ((t - LAST - .1) % T) / 1.7)) / .10) ** 2)
        wire = np.isin(k, (WIRE, ARM))
        facing = np.where(k == ARM, .62, np.clip(n[:, 2] * 3 + .35, .03, 1)) * np.clip(1.1 + p[:, 2] * .55, .25, 1.3)
        gold = g.ramp(.16 + .75 * lit + .9 * shine + .9 * click + .8 * sweep, DEEP, MAIN, LIGHT) * facing[:, None]

        streak = np.exp(-((np.mod(p[:, 0] * .8 + (p[:, 1] - LOW) * .6 + .34, .92) - .46) / .075) ** 2) * (1 - loose)
        glint = np.clip(np.abs(n @ np.array([-.30, .42, .86])), 0, 1) ** 14 * loose
        glass = GLASS_DIM + GLASS_LIT * (.30 * loose + .55 * streak + 1.2 * glint + 1.3 * sweep + .5 * click)[:, None]

        cracked = np.clip((self.front(t) - self.edge) / .05, 0, 1) if t < SNAP or t > T - .7 else 0.
        crack = LIGHT * (1.15 * cracked + .85 * loose * (.45 + glint))[:, None] + MAIN * (1.7 * healed + 1.2 * click)[:, None]

        beat = .5 + .5 * np.sin(2 * np.pi * (5 * t / T + self.p[:, 1] * 1.2))
        red = ACCENT * (.95 + .35 * beat + 1.3 * click)[:, None]
        rim = lerp(ACCENT, LIGHT, .34) * (1.1 + .3 * beat + click)[:, None]

        col = np.select([wire[:, None], (k == GLASS)[:, None], (k == CRACK)[:, None], (k == SCAR)[:, None]], [gold, glass, crack, red], rim)
        for pick, hide in ((k == WIRE, .05), (k != WIRE, 0)):            # you can see the arms through the glass
            on = np.flatnonzero(pick & (col.max(1) > .012))
            g.letters(img, p[on], col[on], self.size[on], [self.chars[i] for i in on], s, hide=hide, tip=tip[on])
        if SNAP < t < LAST + 2.2:
            q, rgb = self.sparks(t)
            g.letters(img, self.view(q, t), rgb, np.full(len(q), 9.), ["REPARO"[i % 6] for i in range(len(q))], s, hide=0)


def code():
    """What scrolls along the bottom: one plain line, then real code from this file."""
    return "glasses = reparo(glasses)\n\n\n" + inspect.cleandoc("\n" + inspect.getsource(Scene.reparo)) + "\n"


def render(t, sc, s=1.):
    img = np.zeros((int(H * s) // 2 * 2, int(W * s) // 2 * 2, 3), np.float32)
    sc.draw(img, t, s)
    g.glitch(img, max((abs(t - at) < wide) * k for at, wide, k in HITS), int(t * FPS), s)
    a, b = float(np.clip((HOOK_ENDS - t) / .3, 0, 1)), show(t, CTA_STARTS, T - .2, .25, .2)      # the hook is there in frame one
    a = max(a, float(np.clip((t - T + .2) / .2, 0, 1)))                                       # and fades in just before the loop
    g.shade_behind(img, 1. if t > T - .4 else max(a, b), s)
    g.put(img, HOOK[0], 276, 50, LIGHT * 1.1, a, s)
    g.put(img, HOOK[1], 360, 46, ACCENT * 1.3, a, s)
    g.put(img, CTA[0], 276, 66, ACCENT * 1.3, b, s)
    g.put(img, CTA[1], 360, 44, LIGHT, b, s)
    g.put(img, HANDLE, 1352, 24, MAIN * .8, 1.2, s, bold=False)
    if not hasattr(sc, "code"):
        sc.code = g.code_strip(code(), (MAIN * 200, DEEP * 230, LIGHT * 230, ACCENT * 255), s)
    g.code_panel(img, sc.code, t / T, s)
    return g.finish(img, s, .85, int(t * 1000))


_job = {}


def _init(s):
    cv2.setNumThreads(1)
    _job.update(sc=Scene(), s=s)


def _still(t):
    return render(t, _job["sc"], _job["s"])


def _work(n):
    return _still(n / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--still", type=float, nargs="+")
    a = ap.parse_args()
    s = .5 if a.draft else 1.
    os.makedirs("out", exist_ok=True)
    Scene()                    # a mistake in the scene stops here, not in every worker
    if a.still is not None:
        with Pool(min(8, len(a.still)), _init, (s,)) as pool:
            cv2.imwrite("out/still.png", np.concatenate(pool.map(_still, a.still, chunksize=1), 1)[..., ::-1])
        return print("Saved out/still.png")
    out = "out/draft.mp4" if a.draft else "out/reel.mp4"
    g.write_video(out, round(T * FPS), s, _init, _work)
    import sound                # it reads its timing from this file, so it can only load now
    sound.add(out)
    g.export(out, COVER_AT)


if __name__ == "__main__":
    main()
