# VolcAshDB 2025, labelled particle images (re-hosted subset)

This dataset is a **re-hosted subset** of VolcAshDB 2025. It is not the
original release and adds no new observations.

## Original work and attribution (CC-BY-4.0)

- Data: Benet, D., Costa, F., Migadel, K., Lee, D. W. J., D'Oriano, C.,
  Pompilio, M., Nurfiani, D. & Rifai, H. VolcAshDB 2025, figshare collection,
  doi:10.6084/m9.figshare.c.7644656, https://doi.org/10.6084/m9.figshare.c.7644656
- Data descriptor: Benet et al., "A repository-hosted dataset of volcanic ash
  particle images and features", Scientific Data 12:681 (2025),
  doi:10.1038/s41597-025-04942-9.
- License of the data: Creative Commons Attribution 4.0 International
  (CC-BY-4.0), https://creativecommons.org/licenses/by/4.0/. Please cite the
  original authors and the figshare DOI above when you use these files.

## What was changed

- **Subset.** Of the 11,808 particle images in the original `particles.zip`,
  only the 9,087 that carry one of the four main classes are included
  (altered material 3,615, lithic 2,737, juvenile 1,870, free crystal 865),
  from 22 samples and 10 volcanoes. The 2,721 particles of the laboratory
  `-EXP` samples carry no main class and are excluded.
- **Images are unmodified.** Every PNG in `images-labelled.zip` is
  byte-identical to the file of the same name in the original `particles.zip`.
- **Labels.** `labels.csv` (`file,label,sub_type,sample,volcano`) was derived
  from the original `Particle_features.xlsx` and `particles_backup.json`; the
  `label` and `sub_type` values are the source's own, verbatim.
- **Preparation added.** `splits.json` and `PREPARATION.md` hold one official
  sample-grouped split: stratified group 5-fold cross-validation on `label`,
  grouped by `sample` (no sample in two folds), repeated with seeds 0, 1 and 2
  (preparation version 1). `qc.json` records the measured quality checks.

## Files

| File | Content |
|---|---|
| `images-labelled.zip` | 9,087 PNGs, flat, named exactly as in `labels.csv` (`file` column); deterministic STORED zip, sha256 `ecc9dfcab1a7c9f38b620af527b1605ac3d173c1caad2b64c763ffa42406ece4` |
| `labels.csv` | one row per image: file, main class, sub-type, sample, volcano; sha256 `72ad0530a7e4876627cf3320255c5dcfa8f99ce5cb0c6daeb703679365b54239` |
| `splits.json` | sample-to-fold assignment, preparation version 1 |
| `PREPARATION.md` | how the split was made and its per-fold counts |
| `qc.json` | rows, class balance, group counts and quality status |

## Limits

The original collection contains no Colombian volcano; nothing in this subset
represents Colombian ash.
