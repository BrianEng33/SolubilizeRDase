# SolubilizeRDase

SolubilizeRDase performs local, structure-guided protein sequence optimization. It starts with a wild-type amino acid sequence and repeatedly proposes mutations, scores those sequences with three protein models, and keeps a diverse Pareto-optimal population.

Main implementation is in [`solubilize.py`](./solubilize.py). It uses pymoo only for non-dominated sorting and crowding-distance-based Pareto ranking. It does not currently use pymoo's `Problem`, `NSGAII`, or `minimize` interfaces; crossover, mutation, tournament selection, population survival, caching, and the round loop are implemented directly in this script.

## Objectives

For each candidate sequence, the script computes:

1. **Solubility probability**: DeepSolNet predicts whether the sequence is soluble. Higher is better.
2. **ESM3 structure-conditioned negative log-likelihood (NLL)**: ESM3 evaluates the probability of the mutant residues while conditioned on the input structure and secondary structure. Lower is better.
3. **JanusDDG change in folding stability (ddG)**: JanusDDG predicts the change in folding free energy from the wild-type sequence. Higher indicates a more stabilizing predicted change.

The objective tuple is converted to minimization form in [`objective_tuple`](./solubilize.py#L103-L106):

(I believe these line numbers are correct...)

```python
(-soluble_probability, esm_nll, -janus_ddg)
```

This means minimizing DeepSolNet's negated probability favors high solubility, minimizing ESM3 NLL favors residues well supported by the structure-conditioned model, and minimizing negated JanusDDG favors high predicted ddG.

## Environment Setup

requirements.txt and della_req.txt files are provided that should allow for environment recreation needed to run the main v2solubilize.py script.  

Download the large scorer weights after installing the Python dependencies:

```bash
python download_models.py
```

The script skips files that are already present. It uses Git LFS for the DeepSolNet classifier, the Hugging Face cache for ESMC, the same Hugging Face snapshot download used by the ESM3 scorer, and the JanusDDG/Fair-ESM model URLs used by its scorer. Install Git LFS and initialize the `models/DeepSolNet` submodule before running it. The initial download requires several gigabytes of free disk space.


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

### Script Arguments
Pass arguments as flags. Sequence and structure are required, defaults exist for other settings.  
- `--sequence`: Required: Wild-type protein identifier and sequence, or path to a single-record FASTA file.
- `--sequences`: Required*: If sequence is not provided, sequences points to a FASTA file of protein sequences in which the very first sequence is the wild-type protein, and all following sequences are used as a starting population of solutions. 
  - *Either the sequence or sequences flag must be provided, but not both.
  - For this, we made a generate-variants.py script. 
- `--structure`: Required: Wild-type PDB or mmCIF structure. Only one chain is considered to be the sequence and structural ensembles are currently not supported, but this may be added later. 
- `--mut-rate`: Mutation rate is a float between 0 and 1 inclusive, that is the probability a given residue of a protein sequence will get mutated during the mutation phase. Since every residue of a sequence is considered, this decimal should also be roughly the fraction of residues that end up being mutated in a length 100 protein. If not provided, default is 0.3. 
- `--prob-AA`: Set universal probabilities of mutating to a certain amino acid. Format is a JSON string of amino-acid and prob pairs, like so: 
 --config '{"A": 0.6, "D": 0.15, "R": 0.15}'
If the floats do not add up to 1, divide all by the sum of the numbers and use this new list as the probabilities. Default is uniform probability over the 20 amino acids. 
- `--elite-pop`: Size of the base population of solutions that moves onto the next round, where members of the base population are selected based on the Pareto front they are placed in, as well as crowding distance within a front if necessary. Default is 200 solutions (sequences). 
- `--nonbest-pop`: Number of randomly selected, non-best solutions that survive to the next round. This number plus 'elite-pop' is the total population size cap. "Non-best" can include any of the sequences that were not chosen under elite-pop rules. Default number of diverse solutions (sequences) is 100. 
- `--rounds`: Number of evolutionary rounds. Must be at least 1. Default is 200 rounds if this flag is not provided. 
- `--additional-rounds`: Additional rounds that are added to total rounds of optimization. These additional rounds do not randomly accept non-best solutions, and instead adhere strictly to the elitism within the Pareto fronts (per standard NSGA-II). This allows for refinement of the final population of solutions within the region(s) of sequence space that the algorithm has settled on (the non-best solutions kept for diversity previously prevented this). 
- `--fixed-residues`: 1-based residue indices that cannot be altered by crossover and have 0 probability of mutation. Format is separated by commas or whitespace. If not provided, default is no fixed residues.
- `--preserve-ddg`: Use this flag to optimize ddg to be close to 0, corresponding with lower net change in folding stability, rather than strictly higher folding stability. 
- `--outdir`: Directory for the final FASTA and CSV. Defaults to the current working directory. 
- `--immdir`: Directory for intermediate JanusDDG files and score history; defaults to the current working directory.
- `--job-name`: Adds a matching subdirectory and filename prefix to generated final, history, and JanusDDG files.
- `--chain-id`: Structure chain to use, or `detect` to infer a single usable chain. Default if not provided is to detect the chain from the structure file. 
- `--cpu-only`: Runs compatible model inference on CPU.
- `--janus-cpu-only`: Runs only JanusDDG on CPU while DeepSolNet/ESMC and ESM3 use CUDA when available. `--cpu-only` still forces all scorers to CPU.
- `--esm3-batch-size`: Sequences per ESM3 forward pass (default: 32). Increase gradually if memory permits; reduce if inference runs out of memory.
- `--janus-embedding-batch-size`: Sequences per JanusDDG ESM2 embedding pass (default: 8).
- `--janus-prediction-batch-size`: Candidates per JanusDDG prediction batch (default: 16).
- `--deepsol-embedding-batch-size`: Sequences per DeepSolNet ESMC embedding pass (default: 5).
- `--deepsol-prediction-batch-size`: Sequences per DeepSolNet classifier prediction batch (default: 5).
- `--seed`: Integer seed for Python's evolutionary random operations (default: 1), or `random` to choose and print a fresh seed at startup.

For example:

```bash
python solubilize.py inputs/protein.fasta inputs/protein.cif \
  --rounds 10 \
  --fixed-residues "1, 2, 50" \
  --chain-id A \
  --elite-pop=100
  --nonbest-pop=50
  --job-name example_run \
  --outdir outputs \
  --immdir intermediates \ 
  --preserve-ddg 
  --seed=random
```

With `--job-name example_run`, both `--outdir` and `--immdir` receive an `example_run` subdirectory. This lets outdir and immdir be reused across multiple jobs.

Also consider using generate-variants.py to generate a starting population of randomly mutated sequences that share some minimum level of sequence similarity with the wildtype input (configurable). Usage:

```python
python generate-variants.py \
--id=A6RdhA-batchvars8 \
--sequence=HELLOWORLD \
--count 199 \
--min-similarity 0.3 \
```

## Implementation Overview

The complete workflow is orchestrated by [`main`](./solubilize.py#L611-L641):

1. Parse the protein and fixed residue list.
2. Resolve output and intermediate directories.
3. Initialize all three scorers.
4. Run a diversity- and exploration-focused optimization loop that involves crossover, mutation, evaluation/scoring, Pareto front generation and survivor selection.  
5. Take extra runs to refine the set of elite, non-dominated solutions, without focusing on diversity.
6. Rank the final population and write FASTA and CSV outputs.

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

[`parse_sequence`](./solubilize.py#L35-L78) accepts a FASTA path, an inline FASTA record, or several identifier/sequence formats. It removes whitespace and validates that the sequence contains only the standard amino acid alphabet `ACDEFGHIKLMNPQRSTVWY`. Sequences should be greater than length 3. 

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

[`_crossover`](./solubilize.py#L150-L165) chooses 2 random crossover points between 1 and `len(wildtype) - 1`, gets the range of residues in between these points in the two chosen parent sequences, between these points to generate new offspring. Example: If the points are 3 and 19, then residues 4 all the way to 18 are swapped in the two children sequences. To make this logic work, the crossover points cannot be the same position, or adjacent positions. 

Fixed residues are restored to their wild-type amino acids after crossover so that these residues are fixed across all solutions. 

Note: in this script binary tournament selection is not a separate preliminary phase but rather just the first part of an iterative loop done for the crossover phase of a round of optimization. It is also valid to decide all the parent match-ups ahead of time. 

### Mutation

[`_mutants`](./solubilize.py#L168-L182) 
For every sequence in the mutant population, the algorithm mutates non-fixed residues with probability equal to the mutation rate (set by the mut-rate input flag). Residues are mutated in place to one of the 20 standard amino acids according to assigned residue probability values (set by the prob-AA input flag). Mutations do not create new copies of the offspring, rather the offspring from the crossover operation are simply modified. 

If there are exact duplicate sequences that arise from the mutation operator, redundant ones are thrown away. 

### Survivor Selection

[`_survivors`](./solubilize.py#L216-L237) orders the combined population by:

1. Pareto rank.
2. Crowding distance.
3. Number of mutations from the wild type.
4. Candidate identifier.

If the population is at or below the cap set by --elite-pop=c, all solutions survive. If there are more than c solutions, highest ranked solutions move on, with larger crowding distance as a tie-breaker. Then the remaining solutions are randomly picked without regard for their front to survive to the next round. Only --nonbest-pop=b of these non-best solutions are picked. All sequences after the b'th survivor do not move on. 

However if --additional-rounds=a > 0, and the current round # is greater than the # of rounds (given as the input --rounds=r), the round is meant to clean up the solution pool by switching to prue elitism, so it accepts only the best c + b solutions according to the Pareto fronts, without picking any random non-best solutions. Tie-breaker is crowding-distance as always. 

The `elite_count=100` and `population_cap=150` arguments are defined in [`run_optimization`](./solubilize.py#L242-L252), while the actual ranking and truncation occur in `_survivors`.

## Round Execution

[`run_optimization`](./solubilize.py#L242-L292) begins with only the wild-type [`Candidate`](./solubilize.py#L29-L32). Each round:

1. Uses the current population as potential parents.
2. Runs tournament selection and crossover once for every parent when the population contains multiple sequences, producing an offspring population of sequences.
3. Restore fixed residues, eliminate redundant sequences from crossover.
4. Apply the mutation operator to every sequence in the offspring population, which is defined by the mutation rate and the preset probability any residue gets changed to a certain amino acid. 
5. Scores only sequences missing from the history cache.
6. Verifies that every pooled sequence received all three scores.
7. Computes Pareto ranks and crowding distance.
8. Survivors move on depending on the elite-pop and nonbest-pop sizes, and only the best solutions survive during additional rounds. 
9. Writes the updated history CSV and prints the round summary. Results are printed into an output CSV with their 3 scores.

At the end of the initial-population scoring and each round, the script prints elapsed scoring time for DeepSolNet, ESM3, and JanusDDG. JanusDDG additionally reports embedding/preprocessing and prediction time. Each timer resets after its report; cached sequences are not timed.

JanusDDG batches ESM2 embeddings and model predictions using the two Janus batch-size options above. Its wild-type ESM2 embedding is cached in the intermediate directory and reused across scoring rounds for the same sequence.

The loop terminates after the configured number of rounds. It does not use a NSGA-II convergence metric.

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

Wild-type and mutant strings are supplied because JanusDDG evaluates ddG relative to the host sequence. With `--job-name name`, the scorer creates `name_janusddg_input.csv`, `name_janusddg_output/`, and a result file named `Result_name_janusddg_input.csv` in `--immdir`. The history CSV is also prefixed with the job name, and the scorer returns `0.0` for a wild-type sequence.

### Device Selection

[`_device`](./solubilize.py#L295-L302) selects CPU or CUDA. MPS is converted to CPU inside `ESM3Scorer` for compatibility. `--cpu-only` forces CPU for all compatible model paths.

## Structure Loading

[`load_structure_protein`](./solubilize.py#L305-L326) loads PDB or mmCIF structures into an ESM protein object.

- PDB files are loaded directly by ESM.
- mmCIF files are converted through Biotite.
- `--chain-id detect` selects the first chain in the structure when chain-id is not explicitly provided. 
- The selected chain is validated against the wild-type sequence and residue count.

## Outputs

[`write_outputs`](./solubilize.py#L561-L594) ranks the final population and writes two files:

```text
<job_name>_<identifier>_results.fasta
<job_name>_<identifier>_results.csv
```

The FASTA file contains final candidate sequences in Pareto rank order. The CSV file contains:

```text
ID,Pareto_Front,Sequence,DeepSolNet_Solubility_Probability,ESM3_NLL,JanusDDG_DeltaDeltaG
```

The score headers identify the values: DeepSolNet solubility probability, ESM3 negative log-likelihood, and JanusDDG predicted delta-delta-G. `Pareto_Front` is displayed as a 1-based human-readable front number, while the internal rank is 0-based.

The FASTA and CSV both sort candidates by:

1. Pareto front.
2. Mutation count from the wild type.
3. Candidate identifier.

The history CSV also stores all three scores. With `--job-name`, the history and JanusDDG input/result filenames include the job name as well as being placed under the job-name subdirectory.

## Important File and Directory Paths

- [`solubilize.py`](./solubilize.py): CLI, evolutionary operators, scoring orchestration, and output generation.
- [`models/`](./models): Local model sources, weights, and caches.
- [`reference-files/`](./reference-files): Standalone ESM examples and reference scripts.
- [`inputs/`](./inputs): Example protein sequences and structures.
- [`outputs/`](./outputs): Suggested location for final generated files.
- [`intermediates/`](./intermediates): Suggested location for JanusDDG and history files.

All scoring is performed locally. Sequence and model data are not sent to a remote server. GPU acceleration is used for compatible models when CUDA is available unless `--cpu-only` is set.


## Acknowledgements

This project was completed under the advising of Dr. Singh and Dr. Atkinson. Thank you to Dr. Singh for pointing out that improving folding stability is not always going to make the protein more functional (this led to implementing a feature where you try to keep the Janus_ddg score as close to 0 as possible, rather than strictly increase it or decrease its negation).

Research computing acknowledgement: the code in this repository was able to run efficiently due to Princeton University’s Research Computing resources.