# `v2solubilize.py` Guide

[`v2solubilize.py`](./v2solubilize.py) is an alternative optimizer implementation. It leaves `solubilize.py` unchanged and reuses its model scorers and shared parsing/history helpers.

## What Changed

### Starting Sequences

Provide exactly one of `--sequence` or `--sequences`, and always provide `--structure` ([CLI options](./v2solubilize.py#L456)).

- `--sequence` accepts `ID:SEQUENCE`, `ID SEQUENCE`, inline FASTA, or a FASTA file containing one record ([single-sequence parsing](./v2solubilize.py#L93)).
- `--sequences` accepts a FASTA file. Its first record is the wild type; later records seed the initial population ([FASTA parsing](./v2solubilize.py#L51), [initial population setup](./v2solubilize.py#L537)).
- Sequences must contain only the 20 standard amino acids and be longer than three residues. Starting sequences must match the wild type in length. The initial seeds are scored as supplied. During the first round, crossover can pass their fixed-site identities to offspring while mutation still skips fixed positions. After first-round mutation, fixed positions are restored across parents and offspring, and resulting duplicates are removed before scoring. Later rounds retain the fixed-residue invariant.

### Evolution and Diversity

- **Binary tournament selection** prefers lower Pareto rank, then higher crowding distance; exact ties are broken randomly ([tournament selection](./v2solubilize.py#L199)).
- **Two-point crossover** swaps the segment between two non-adjacent cut points. Fixed positions are restored to the wild type in both children ([crossover](./v2solubilize.py#L217)).
- **Per-residue mutation** independently considers each non-fixed position with probability `--mut-rate` (default `0.3`). `--prob-AA` accepts JSON amino-acid weights; values are normalized, and the current residue is excluded when selecting a replacement ([probability parsing](./v2solubilize.py#L122), [mutation](./v2solubilize.py#L249)).
- During the configured `--rounds` (default `200`), survival keeps the best `--elite-pop` candidates and randomly samples up to `--nonbest-pop` others. These values set the population cap together ([survival selection](./v2solubilize.py#L274), [CLI defaults](./v2solubilize.py#L484)).
- `--additional-rounds` adds a refinement phase. It uses the same Pareto and crowding ordering but disables random non-best survivor selection ([optimization loop](./v2solubilize.py#L305)).
- The script prints separate DeepSolNet, ESM3, and JanusDDG scoring times for the initial population and each round. Timers reset after each report; cached sequences do not contribute.
- JanusDDG reports its embedding/preprocessing and prediction times alongside its total time. The wild-type ESM2 embedding is cached between rounds, and both embedding and prediction are batched.

### Objectives

All objectives are represented in minimization form: solubility probability is negated, ESM3 NLL is minimized, and JanusDDG is normally negated so higher predicted ddG is favored. With `--preserve-ddg`, the third objective becomes `abs(JanusDDG)`, favoring values near zero ([objective conversion](./v2solubilize.py#L151), [flag](./v2solubilize.py#L504)).

### Outputs

The final CSV includes `ID`, `Pareto_Front`, `Sequence`, `DeepSolNet_Solubility_Probability`, `ESM3_NLL`, `ESM3_NLL_Per_Residue`, and `JanusDDG_DeltaDeltaG`; the front number is one-based. `ESM3_NLL_Per_Residue` is a JSON list of mutated-position contributions, each with a one-based `position`, a `mutation` label, and its `nll`. These contributions sum to `ESM3_NLL`; unchanged positions are omitted. A matching FASTA is also written ([output writer](./v2solubilize.py#L453)). With `--job-name`, final outputs, history, and JanusDDG input/result files include the job name in their filenames and are placed under a matching subdirectory ([output path setup](./v2solubilize.py#L677)).

The score history is read and written through the existing helpers from `solubilize.py`; uncached sequences are scored and added as the run proceeds ([history and scoring loop](./v2solubilize.py#L305)).

Use `--janus-cpu-only` to run JanusDDG on CPU while DeepSolNet/ESMC and ESM3 use CUDA when available. The broader `--cpu-only` flag forces all scorers to CPU.

ESM3 caches invariant structure tokens and scores candidates in batches of 32 by default; adjust `--esm3-batch-size` to fit the available memory. Coordinate-conditioned transformer computation still runs per batch.

JanusDDG uses `--janus-embedding-batch-size` (default: 8) and `--janus-prediction-batch-size` (default: 16). Increase these gradually if memory permits.

DeepSolNet uses `--deepsol-embedding-batch-size` (default: 5) for ESMC embedding inference and `--deepsol-prediction-batch-size` (default: 5) for its classifier. These independent batch sizes can be increased gradually if GPU memory permits.

## Libraries and Reuse

- **Python standard library**: `argparse` defines the CLI; `csv` handles final output; `json` parses amino-acid weights; `random` drives seeded selection and variation; `math` validates and transforms values; and `re`, `dataclasses`, `pathlib`, and `typing` support parsing and data structures ([imports](./v2solubilize.py#L3)).
- **NumPy** builds the objective matrix used for ranking ([import](./v2solubilize.py#L13), [Pareto ranking](./v2solubilize.py#L159)).
- **pymoo** provides `NonDominatedSorting`. The optimization loop, tournament selection, crowding-distance calculation, crossover, mutation, and survivor selection are implemented in this script—not through pymoo's `NSGAII` class ([import](./v2solubilize.py#L16), [ranking and crowding](./v2solubilize.py#L159)).
- **Model inference is reused, not reimplemented**: `v2solubilize.py` imports `ModelScorers` and invokes it for candidate scoring ([shared imports](./v2solubilize.py#L20), [scorer setup](./v2solubilize.py#L560)). The underlying PyTorch, ESMC/DeepSolNet, ESM3, and JanusDDG integration remains in [`solubilize.py`](./solubilize.py#L543).

## Example

Start from a single wild-type sequence:

```bash
python3 v2solubilize.py \
  --sequence "protein_id:SEQUENCE" \
  --structure inputs/protein.cif \
  --rounds 100 \
  --additional-rounds 20 \
  --mut-rate 0.3 \
  --elite-pop 200 \
  --nonbest-pop 100 \
  --preserve-ddg
```

Or seed the population from a multi-record FASTA:

```bash
python3 v2solubilize.py \
  --sequences inputs/starting_population.fasta \
  --structure inputs/protein.cif \
  --rounds 100
```

For `--prob-AA`, provide a JSON object such as `'{"A": 0.6, "D": 0.2, "R": 0.2}'`. For fixed sites, pass one-based indices, for example `--fixed-residues "1, 2, 50"`.
