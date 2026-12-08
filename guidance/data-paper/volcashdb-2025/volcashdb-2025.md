# VolcAshDB 2025 dataset card

Dataset guidance for the experiments protocol, summarized in our own words from the ingested data descriptor (Benet et al., Scientific Data 12:681, 2025, doi 10.1038/s41597-025-04942-9; full ingestion in guidance/reference-papers/benet2025-volcashdb-dataset/). It bounds what the experiments may claim.

## What the data is

- 11,808 individual volcanic ash particle images from 53 samples across 13 volcanoes (25 eruptions), plus 33 hand-crafted features per particle (shape, texture, color).
- Images are binocular, multi-focus fused optical microscope scans on a white background, from two setups (a Leica scanning stage in Singapore and a Keyence VHX-7000 in Paris), segmented per particle with FastSAM and color-normalized on the background.
- Grain size: the coarsest available sieve fraction of each sample (between 0.125 mm and 1 mm meshes).
- Labels come from expert visual inspection into four main types: free crystal, altered material, juvenile and lithic, with finer sub-type codes in each label.
- Three sample families are experimentally modified ash (Etna, Stromboli, Vesuvius) produced by crushing and lab alteration; the rest are natural eruption deposits.
- Class proportions differ strongly by volcano; Toba has only 40 particles and Marapi 2,776.

## Access and license

- Repository: figshare collection doi 10.6084/m9.figshare.c.7644656, bulk download of the particle image folder and the feature spreadsheet.
- Dataset license recorded in datasets/registry.json as CC-BY-4.0 (attribution). The article text itself is CC BY-NC-ND 4.0 and is not redistributed.

## What the data can and cannot support

- It supports particle-level four-class classification and calibration studies, with grouping by sample and by volcano so that particles from one sample never fall on both sides of a split.
- It contains no Colombian volcano. Any claim about Colombian ash (Nevado del Ruiz, Galeras) is out of reach of this dataset and needs separately collected, expert-labelled Colombian samples.
- Two acquisition setups and lab-made samples make setup and volcano shift testable as held-out groups, which is the closest available proxy for deployment on unseen eruptions.
- The image resolution analysis in the descriptor reports that features shift only below a pixel-per-area threshold that the average image exceeds, so downsampling for edge inference must be reported as a controlled variable.
