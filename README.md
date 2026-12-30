# Reparo

Round glasses made of glowing letters crack, shatter, hang in the air, and put themselves back together. A 9 second video that loops, in plain Python.

![Glasses made of glowing letters shattering and mending](docs/preview.gif)

**[See it on my site](https://ericsamuel.dev/reparo)**

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reel.py --draft           # half size, a few seconds
python reel.py                   # full 1080x1920 video with sound, plus a cover
python reel.py --still 0 1.2     # pictures at those seconds
```

Everything lands in `out/`.

## How it works

- Every letter belongs to one of 77 pieces: a shard of glass, a bit of wire, or part of the scar. The cracks are long rays from one point, joined by uneven rungs, so the shards look like real broken glass.
- A piece never forgets where it belongs. It gets a push and a spin, and `reparo()` fades both back to zero.
- The cracks start again just before the end, which is what hides the loop.
- `sound.py` makes the sound effects from math alone, no recordings. Each piece plays its own note at the moment it lands.

| File | What it does |
|---|---|
| `reel.py` | The glasses, the scar, the movement and the words |
| `glow.py` | Drawing letters in 3D, the glow, the scrolling code and the export |
| `sound.py` | The sound effects |

Change the words, colors and timing at the top of `reel.py`. Put your own name in `HANDLE`.

---

Made by [Eric Samuel](https://ericsamuel.dev). If you like it, a star would make my day.

Fan art, not affiliated with Harry Potter, Warner Bros. or HBO. The code is under the MIT License.
