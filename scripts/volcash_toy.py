"""Seeded procedural toy set of volcanic ash particle images (four classes).

Each image is a 224 x 224 RGBA particle on a white background, mimicking the
VolcAshDB layout (segmented particle, alpha channel = particle mask). Classes
differ by shape, texture and color statistics so a classifier can learn them,
and every particle belongs to a synthetic sample (and a synthetic volcano) so
sample-grouped splits can be exercised before the real data is used.

    free_crystal  faceted convex polygon, saturated uniform color, smooth texture
    juvenile      irregular blob with vesicles (holes), dark glassy color
    lithic        rounded-angular blob, grey-brown, speckled granular texture
    altered       irregular blob, whitish-yellow, fine high-contrast granular texture

Same seed and parameters, same bytes. Usage:

    python scripts/volcash_toy.py --out datasets/volcash-toy --seed 0 \
        --n-samples 8 --n-per-sample 40 --size 224
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = ("altered", "free_crystal", "juvenile", "lithic")
GENERATOR_VERSION = 1


def _polar_blob(rng, size, n_harm, rough, radius):
    """Mask of a star-shaped blob whose radius is a random Fourier series of the angle."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = size / 2 + rng.normal(0, size * 0.03, 2)
    ang = np.arctan2(yy - c[0], xx - c[1])
    dist = np.hypot(yy - c[0], xx - c[1])
    r = np.ones_like(ang)
    for k in range(2, n_harm + 2):
        r += rough / k * rng.normal() * np.cos(k * ang + rng.uniform(0, 2 * np.pi))
    return dist <= radius * size * np.clip(r, 0.4, 1.6)


def _polygon(rng, size, n_vert, radius):
    """Mask of a convex polygon (faceted crystal)."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = size / 2 + rng.normal(0, size * 0.03, 2)
    angles = np.linspace(0, 2 * np.pi, n_vert, endpoint=False) + rng.uniform(-0.25, 0.25, n_vert) * (2 * np.pi / n_vert)
    angles = np.sort(np.mod(angles + rng.uniform(0, 2 * np.pi), 2 * np.pi))
    stretch = rng.uniform(0.6, 1.0)
    pts = np.stack([np.cos(angles), stretch * np.sin(angles)], 1) * radius * size
    rot = rng.uniform(0, np.pi)
    rmat = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    pts = pts @ rmat.T + c[::-1]
    inside = np.ones((size, size), bool)
    for i in range(n_vert):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n_vert]
        inside &= (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0) >= 0
    if inside.sum() < 0.02 * size * size:  # degenerate orientation: flip winding
        inside = np.ones((size, size), bool)
        for i in range(n_vert):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n_vert]
            inside &= (x1 - x0) * (yy - y0) - (y1 - y0) * (xx - x0) <= 0
    return inside


def _texture(rng, size, sigma, amp):
    noise = ndimage.gaussian_filter(rng.normal(size=(size, size)), sigma)
    noise /= noise.std() + 1e-8
    return amp * noise


def particle(rng, cls, size, sample_shift):
    if cls == "free_crystal":
        mask = _polygon(rng, size, int(rng.integers(5, 9)), rng.uniform(0.25, 0.38))
        base = np.array([rng.uniform(0.2, 0.5), rng.uniform(0.5, 0.8), rng.uniform(0.3, 0.6)])
        tex = _texture(rng, size, 6.0, 0.03)
    elif cls == "juvenile":
        mask = _polar_blob(rng, size, 6, 0.35, rng.uniform(0.25, 0.36))
        for _ in range(int(rng.integers(3, 10))):  # vesicles
            cy, cx = rng.uniform(0.25, 0.75, 2) * size
            rad = rng.uniform(0.02, 0.06) * size
            yy, xx = np.ogrid[0:size, 0:size]
            mask &= np.hypot(yy - cy, xx - cx) > rad
        base = np.full(3, rng.uniform(0.12, 0.28)) + rng.normal(0, 0.03, 3)
        tex = _texture(rng, size, 3.0, 0.04)
    elif cls == "lithic":
        mask = _polar_blob(rng, size, 4, 0.2, rng.uniform(0.25, 0.36))
        g = rng.uniform(0.35, 0.55)
        base = np.array([g + 0.06, g, g - 0.05])
        tex = _texture(rng, size, 1.2, 0.09)
    else:  # altered
        mask = _polar_blob(rng, size, 8, 0.45, rng.uniform(0.25, 0.36))
        base = np.array([rng.uniform(0.85, 0.95), rng.uniform(0.8, 0.9), rng.uniform(0.55, 0.7)])
        tex = _texture(rng, size, 0.8, 0.12)
    rgb = np.clip(base[None, None, :] + sample_shift[None, None, :] + tex[..., None]
                  + rng.normal(0, 0.01, (size, size, 3)), 0, 1)
    out = np.ones((size, size, 4))
    out[..., :3] = np.where(mask[..., None], rgb, 1.0)
    out[..., 3] = mask.astype(float)
    return (out * 255).round().astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="datasets/volcash-toy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--n-per-sample", type=int, default=40)
    ap.add_argument("--n-volcanoes", type=int, default=4)
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for s in range(a.n_samples):
        sample = f"S{s:02d}"
        volcano = f"V{s % a.n_volcanoes:02d}"
        shift = rng.normal(0, 0.03, 3)  # sample-level color cast (acquisition effect)
        mix = rng.dirichlet(np.full(len(CLASSES), 2.0))  # sample-level class proportions
        for j in range(a.n_per_sample):
            cls = CLASSES[int(rng.choice(len(CLASSES), p=mix))]
            img = particle(rng, cls, a.size, shift)
            name = f"images/{sample}_{j:03d}.png"
            Image.fromarray(img, "RGBA").save(out / name, optimize=True)
            rows.append({"file": name, "label": cls, "sample": sample, "volcano": volcano})
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "label", "sample", "volcano"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    digest = hashlib.sha256((out / "labels.csv").read_bytes())
    for r in rows:
        digest.update((out / r["file"]).read_bytes())
    counts = {c: sum(r["label"] == c for r in rows) for c in CLASSES}
    params = {"generator_version": GENERATOR_VERSION, "seed": a.seed, "n_samples": a.n_samples,
              "n_per_sample": a.n_per_sample, "n_volcanoes": a.n_volcanoes, "size": a.size}
    summary = {"parameters": params, "images": len(rows), "class_counts": counts,
               "sha256_all": digest.hexdigest()}
    (out / "toy.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
