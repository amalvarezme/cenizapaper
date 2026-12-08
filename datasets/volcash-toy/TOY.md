# Toy dataset `volcash-toy`

Seeded procedural images of volcanic ash particles for the proof of concept. Same parameters, same bytes. The generator `scripts/volcash_toy.py` (version 1) draws 224 x 224 RGBA particles on a white background with the alpha channel as particle mask, the layout of VolcAshDB.

| Parameter | Value |
|---|---|
| seed | 0 |
| n_samples | 8 |
| n_per_sample | 40 |
| n_volcanoes | 4 |
| size | 224 |

- Files: `labels.csv` (columns file, label, sample, volcano) and `images/*.png` (320 images); `toy.json` holds the class counts and the sha256 over the labels and every image.
- Classes: altered (whitish-yellow, fine granular texture), free_crystal (faceted convex polygon, saturated uniform color), juvenile (dark glassy blob with vesicles), lithic (grey-brown rounded blob, speckled texture).
- Groups: every particle belongs to a synthetic sample with its own color cast and class mix, and each sample to a synthetic volcano, so the sample-grouped split of the protocol runs unchanged on the toy set.
- The images are not versioned (`.gitignore`); regenerate them byte-for-byte with the command below.

Regenerate: `python scripts/volcash_toy.py --out datasets/volcash-toy --seed 0 --n-samples 8 --n-per-sample 40 --n-volcanoes 4 --size 224`
