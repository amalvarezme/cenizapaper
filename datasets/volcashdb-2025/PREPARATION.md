# Official preparation of `volcashdb-2025` (version 1)

The single preparation the proof of concept and the full experiments both read.
Change it here, never in an experiment's own code.

## Source

- File: `datasets/volcashdb-2025/labels.csv`
- sha256: `72ad0530a7e4876627cf3320255c5dcfa8f99ce5cb0c6daeb703679365b54239`
- Rows: 9087; groups (sample): 22

## Steps

1. Read `datasets/volcashdb-2025/labels.csv`; check its sha256 against the value above and refuse on mismatch.
2. For each of 3 repetitions, assign every `sample` to one of 5 folds by stratified group k-fold on `label`, taking the groups largest first in size strata of 5 that its seed shuffles; no subject appears in two folds of one repetition.
3. A row's fold in a repetition is its group's fold there, read from `splits.json` (`repetitions[i].assignment`); the first repetition is also `assignment`.

## Parameters

| Parameter | Value |
|---|---|
| label | `label` |
| group | `sample` |
| folds | 5 |
| seeds | 0, 1, 2 |

## Folds, seed 0

| Fold | Rows | Groups | Classes |
|---|---|---|---|
| 0 | 2031 | 4 | {"altered material": 554, "free crystal": 79, "juvenile": 733, "lithic": 665} |
| 1 | 1679 | 4 | {"altered material": 760, "free crystal": 221, "juvenile": 336, "lithic": 362} |
| 2 | 1729 | 5 | {"altered material": 794, "free crystal": 244, "juvenile": 187, "lithic": 504} |
| 3 | 1937 | 5 | {"altered material": 610, "free crystal": 185, "juvenile": 255, "lithic": 887} |
| 4 | 1711 | 4 | {"altered material": 897, "free crystal": 136, "juvenile": 359, "lithic": 319} |

## Folds, seed 1

| Fold | Rows | Groups | Classes |
|---|---|---|---|
| 0 | 1635 | 4 | {"altered material": 947, "free crystal": 74, "juvenile": 321, "lithic": 293} |
| 1 | 1651 | 5 | {"altered material": 859, "free crystal": 184, "juvenile": 136, "lithic": 472} |
| 2 | 2077 | 4 | {"altered material": 549, "free crystal": 150, "juvenile": 744, "lithic": 634} |
| 3 | 1938 | 4 | {"altered material": 569, "free crystal": 148, "juvenile": 404, "lithic": 817} |
| 4 | 1786 | 5 | {"altered material": 691, "free crystal": 309, "juvenile": 265, "lithic": 521} |

## Folds, seed 2

| Fold | Rows | Groups | Classes |
|---|---|---|---|
| 0 | 2031 | 4 | {"altered material": 554, "free crystal": 79, "juvenile": 733, "lithic": 665} |
| 1 | 1740 | 4 | {"altered material": 830, "free crystal": 149, "juvenile": 349, "lithic": 412} |
| 2 | 1903 | 4 | {"altered material": 610, "free crystal": 172, "juvenile": 234, "lithic": 887} |
| 3 | 1697 | 5 | {"altered material": 955, "free crystal": 206, "juvenile": 155, "lithic": 381} |
| 4 | 1716 | 5 | {"altered material": 666, "free crystal": 259, "juvenile": 399, "lithic": 392} |
