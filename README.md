# SolubilizeRDase

SolubilizeRDase performs local, structure-guided protein sequence optimization. It starts with a wild-type amino acid sequence and repeatedly proposes mutations, scores those sequences with three protein models, and keeps a diverse Pareto-optimal population.

The implementation is in [`solubilize.py`](./solubilize.py). It uses pymoo only for non-dominated sorting and crowding-distance-based Pareto ranking. It does not currently use pymoo's `Problem`, `NSGAII`, or `minimize` interfaces; crossover, mutation, tournament selection, population survival, caching, and the round loop are implemented directly in this script.

## Objectives

For each candidate sequence, the script computes:

1. **Solubility probability**: DeepSolNet predicts whether the sequence is soluble. Higher is better.
2. **ESM3 structure-conditioned negative log-likelihood (NLL)**: ESM3 evaluates the probability of the mutant residues while conditioned on the input structure and secondary structure. Lower is better.
3. **JanusDDG change in folding stability (ddG)**: JanusDDG predicts the change in folding free energy from the wild-type sequence. Higher indicates a more stabilizing predicted change.

The objective tuple is converted to minimization form in [`objective_tuple`](./solubilize.py#L103-L106):

```python
(-soluble_probability, esm_nll, -janus_ddg)
```

This means minimizing DeepSolNet's negated probability favors high solubility, minimizing ESM3 NLL favors residues well supported by the structure-conditioned model, and minimizing negated JanusDDG favors high predicted ddG.

## Command-Line Usage

The required arguments are an input protein and a structure:

```bash
python solubilize.py "protein_id:SEQUENCE" structure.pdb --rounds 10
```

The sequence argument can also be:

- `identifier:SEQUENCE`
- `identifier SEQUENCE`
- A single-record FASTA file
- An inline FASTA record beginning with `>`

The structure may be a PDB or mmCIF file. Required and optional arguments are defined by [`build_parser`](./solubilize.py#L596-L609).

### Options

- `sequence`: Wild-type protein identifier and sequence, or path to a single-record FASTA file.
- `structure`: Wild-type PDB or mmCIF structure.
- `--rounds`: Number of evolutionary rounds. Must be at least 1.
- `--fixed-residues`: 1-based residue indices that cannot be mutated, separated by commas or whitespace.
- `--outdir`: Directory for the final FASTA and CSV; defaults to the current working directory.
- `--immdir`: Directory for intermediate JanusDDG files and score history; defaults to the current working directory.
- `--job-name`: Adds a matching subdirectory and filename prefix to generated final, history, and JanusDDG files.
- `--chain-id`: Structure chain to use, or `detect` to infer a single usable chain.
- `--cpu-only`: Runs compatible model inference on CPU.
- `--janus-cpu-only`: Runs only JanusDDG on CPU while DeepSolNet/ESMC and ESM3 use CUDA when available. `--cpu-only` still forces all scorers to CPU.
- `--esm3-batch-size`: Sequences per ESM3 forward pass (default: 32). Increase gradually if memory permits; reduce if inference runs out of memory.
- `--janus-embedding-batch-size`: Sequences per JanusDDG ESM2 embedding pass (default: 8).
- `--janus-prediction-batch-size`: Candidates per JanusDDG prediction batch (default: 16).
- `--deepsol-embedding-batch-size`: Sequences per DeepSolNet ESMC embedding pass (default: 5).
- `--deepsol-prediction-batch-size`: Sequences per DeepSolNet classifier prediction batch (default: 5).
- `--seed`: Integer seed for Python's evolutionary random operations, or `random` to choose and print a fresh seed at startup.

For example:

```bash
python solubilize.py inputs/protein.fasta inputs/protein.cif \
  --rounds 10 \
  --fixed-residues "1, 2, 50" \
  --chain-id A \
  --job-name example_run \
  --outdir outputs \
  --immdir intermediates
```

With `--job-name example_run`, both `--outdir` and `--immdir` receive an `example_run` subdirectory.

## Implementation Overview

The complete workflow is orchestrated by [`main`](./solubilize.py#L611-L641):

1. Parse the protein and fixed residue list.
2. Resolve output and intermediate directories.
3. Initialize all three scorers.
4. Run the custom optimization loop.
5. Rank the final population and write FASTA and CSV outputs.

The evolutionary loop is in [`run_optimization`](./solubilize.py#L242-L292).

```text
wild-type sequence
        |
        v
population = [wild type]
        |
        v
for each round:
  crossover parents
  mutate sequences
  score sequences not in history
  rank population with Pareto fronts
  retain a diverse capped population
        |
        v
final Pareto-ranked population
```

## Core Data Model

### `Candidate`

[`Candidate`](./solubilize.py#L29-L32) is an immutable `dataclass` representing one solution in the population:

- `sequence`: The candidate amino acid sequence.
- `identifier`: A readable mutation identifier, for example `protein-A76L-L90A`.

Candidate objects are frozen, so a mutation or crossover creates a new candidate instead of changing an existing one.

### Score Cache

One score tuple is stored for every sequence:

```python
{
    "SEQUENCE": (
        soluble_probability,
        esm_nll,
        janus_ddg,
    )
}
```

The cache is loaded from and written to a CSV history file by [`_read_history`](./solimilize.py#L185-L199) and [`_write_history`](./solubilize.py#L202-L213). With `--job-name`, the filename is also prefixed through the directory setup in [`main`](./solubilize.py#L611-L641).

The default history name is:

```text
<sanitized_identifier>-history.csv
```

The CSV columns are `ID`, `Sequence`, `DeepSolNet`, `ESM3_NLL`, and `JanusDDG`. Caching avoids rescoring sequences that have appeared in earlier rounds or earlier runs using the same history file.

## Input Parsing

[`parse_sequence`](./solubilize.py#L35-L78) accepts a FASTA path, an inline FASTA record, or several identifier/sequence formats. It removes whitespace and validates that the sequence contains only the standard amino acid alphabet `ACDEFGHIKLMNPQRSTVWY`.

[`parse_fixed_residues`](./solubilize.py#L91-L101) converts 1-based residue indices to 0-based set indices and validates that every index is within the sequence.

[`candidate_id`](./solubilize.py#L82-L88) formats sequence changes using standard mutation notation. For example, alanine 76 changing to leucine and leucine 90 changing to alanine becomes `A76L-L90A`.

## Pareto Ranking and Selection

### Objective Conversion

[`objective_tuple`](./solubilize.py#L103-L106) returns the three values in pymoo minimization form.

### Fronts and Crowding Distance

[`pareto_ranks_and_crowding`](./solubilize.py#L108-L138):

1. Converts candidate scores to a NumPy objective matrix.
2. Calls pymoo's `NonDominatedSorting().do(objectives)`.
3. Assigns the first non-dominated set rank 0, the next rank 1, and so on.
4. Computes crowding distance within each front.
5. Gives boundary candidates infinite crowding distance.

Crowding distance preserves diversity by favoring candidates in less densely populated regions of objective space. Pymoo supplies the non-dominated sorting implementation; the script's tournament key and survivor ordering use the resulting ranks and distances.

## Evolutionary Operators

### Tournament Selection

[`_tournament`](./solubilize.py#L141-L147) randomly samples two parents and compares:

```python
(pareto_rank, -crowding_distance, identifier)
```

Lower Pareto rank wins. For equal ranks, larger crowding distance wins. The identifier provides a deterministic final tie-breaker.

### Crossover

[`_crossover`](./solubilize.py#L150-L165) chooses a random cut point between 1 and `len(wildtype) - 1`, then combines the prefix of one parent with the suffix of the other.

Fixed residues are restored to their wild-type amino acids after crossover. This guarantees that no fixed position changes. If the sequence has fewer than two residues, crossover returns the wild type.

### Mutation

[`_mutants`](./solubilize.py#L168-L182) randomly chooses one mutable position and creates one mutant for each of the 19 alternative standard amino acids. Positions designated as fixed are never selected.

Sequences are deduplicated before scoring, so repeated crossover or mutation products do not generate duplicate work.

### Survivor Selection

[`_survivors`](./solubilize.py#L216-L237) orders the combined population by:

1. Pareto rank.
2. Crowding distance.
3. Number of mutations from the wild type.
4. Candidate identifier.

If the population is at or below the cap, all candidates survive. Otherwise, the first 100 candidates are retained as elite candidates and 50 additional candidates are sampled randomly from the remaining pool. This gives the script a configurable population cap of 150 while retaining random diversity outside the explicit Pareto/crowding ordering.

The `elite_count=100` and `population_cap=150` arguments are defined in [`run_optimization`](./solubilize.py#L242-L252), while the actual ranking and truncation occur in `_survivors`.

## Round Execution

[`run_optimization`](./solubilize.py#L242-L292) begins with only the wild-type [`Candidate`](./solubilize.py#L29-L32). Each round:

1. Uses the current population as potential parents.
2. Runs tournament selection and crossover once for every parent when the population contains multiple sequences.
3. Adds each sequence produced by crossover or already present in the population to a sequence-deduplicated pool.
4. Generates 19 single-point mutants for each pooled sequence.
5. Scores only sequences missing from the history cache.
6. Verifies that every pooled sequence received all three scores.
7. Computes Pareto ranks and crowding distance.
8. Retains at most 150 sequences.
9. Writes the updated history CSV and prints the round summary.

At the end of each round, the script also prints elapsed scoring time for DeepSolNet, ESM3, and JanusDDG. JanusDDG additionally reports embedding/preprocessing and prediction time. Each timer accumulates only calls made since the previous round report; cached sequences are not timed.

JanusDDG batches ESM2 embeddings and model predictions using the two Janus batch-size options above. Its wild-type ESM2 embedding is cached in the intermediate directory and reused across scoring rounds for the same sequence.

The loop terminates after the configured number of rounds. It does not use a pymoo or separate convergence callback; round count is the stopping criterion.

## Model Scorers

### `ModelScorers`

[`ModelScorers`](./solubilize.py#L543-L558) is the aggregate scorer used by the optimization loop. It initializes one scorer for every objective and exposes `score_many`, which returns:

```python
sequence -> (deep_sol_probability, esm_nll, janus_ddg)
```

### `DeepSolNetScorer`

[`DeepSolNetScorer`](./solubilize.py#L328-L369) uses ESMC embeddings and a locally stored DeepSolNet classifier checkpoint.

- Loads `models/DeepSolNet/data/models/solubility_model.pth`.
- Encodes each sequence with ESMC.
- Passes embeddings through DeepSolNet.
- Returns the softmax probability for the soluble class.
- A class probability closer to 1 means more soluble.

The script raises an explicit error if the checkpoint is missing or still a Git LFS pointer.

### `ESM3Scorer`

[`ESM3Scorer`](./solubilize.py#L376-L548) conditions ESM3 on the wild-type structure and predicted secondary structure. It caches invariant structure tokens and scores candidates in configurable batches using `--esm3-batch-size`; coordinate-conditioned transformer computation still runs per batch.

- Loads PDB or mmCIF coordinates.
- Verifies that the selected structure chain has the same residue count and sequence as the wild type.
- Predicts and stores the wild-type secondary-structure track.
- Creates a sequence prompt in which mutated residues are masked.
- Leaves structure and secondary structure available to the model.
- Sums the negative log probabilities of each changed residue.

The returned score is approximately 0 for a wild-type sequence and generally increases as ESM3 finds the candidate residue choices less likely under the supplied structural context.

### `JanusDDGScorer`

[`JanusDDGScorer`](./solubilize.py#L463-L541) writes the candidate set to a temporary CSV, invokes the local JanusDDG process, and reads its ddG predictions.

The intermediate CSV format is:

```csv
ID,Sequence,MTS
variant_0,WILDTYPE,A76L-L90A
```

Wild-type and mutant strings are supplied because JanusDDG evaluates ddG relative to the host sequence. The scorer creates an input CSV and results directory in `--immdir`; when `--job-name` is set, the JanusDDG input and result filenames include that name. It returns `0.0` for a wild-type sequence.

### Device Selection

[`_device`](./solubilize.py#L295-L302) selects CPU or CUDA. MPS is converted to CPU inside `ESM3Scorer` for compatibility. `--cpu-only` forces CPU for all compatible model paths.

## Structure Loading

[`load_structure_protein`](./solubilize.py#L305-L326) loads PDB or mmCIF structures into an ESM protein object.

- PDB files are loaded directly by ESM.
- mmCIF files are converted through Biotite.
- `--chain-id detect` selects the first chain in the structure.
- The selected chain is validated against the wild-type sequence and residue count.

## Outputs

[`write_outputs`](./solubilize.py#L561-L594) ranks the final population and writes two files:

```text
<job_name>_<identifier>.fasta
<job_name>_<identifier>.csv
```

The FASTA file contains final candidate sequences in Pareto rank order. The CSV file contains:

```text
ID,Pareto_Front,Sequence
```

Where `Pareto_Front` is displayed as a 1-based human-readable front number, while the internal rank is 0-based.

The FASTA and CSV both sort candidates by:

1. Pareto front.
2. Mutation count from the wild type.
3. Candidate identifier.

The final `Pareto_Front` column is also written to the CSV, but objective score values are retained only in the history CSV.

## Important File and Directory Paths

- [`solubilize.py`](./solubilize.py): CLI, evolutionary operators, scoring orchestration, and output generation.
- [`models/`](./models): Local model sources, weights, and caches.
- [`reference-files/`](./reference-files): Standalone ESM examples and reference scripts.
- [`inputs/`](./inputs): Example protein sequences and structures.
- [`outputs/`](./outputs): Suggested location for final generated files.
- [`intermediates/`](./intermediates): Suggested location for JanusDDG and history files.

All scoring is performed locally. Sequence and model data are not sent to a remote server. GPU acceleration is used for compatible models when CUDA is available unless `--cpu-only` is set.
