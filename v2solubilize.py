from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
except ImportError as exc:
    raise SystemExit("Install pymoo in the active environment: python -m pip install pymoo") from exc

from solubilize import (
    AMINO_ACIDS,
    ModelScorers,
    _read_history,
    _write_history,
    candidate_id,
    parse_fixed_residues,
    parse_seed,
)


@dataclass(frozen=True)
class Candidate:
    sequence: str
    identifier: str


def _restore_and_deduplicate_population(
    candidates: Iterable[Candidate],
    identifier: str,
    wildtype: str,
    fixed_positions: set[int],
) -> dict[str, Candidate]:
    restored: dict[str, Candidate] = {}
    for candidate in candidates:
        sequence = list(candidate.sequence)
        for position in fixed_positions:
            sequence[position] = wildtype[position]
        restored_sequence = "".join(sequence)
        restored.setdefault(
            restored_sequence,
            Candidate(
                restored_sequence,
                candidate_id(identifier, wildtype, restored_sequence),
            ),
        )
    return restored


def _validate_sequence(sequence: str, identifier: str) -> str:
    sequence = re.sub(r"\s+", "", sequence).upper()
    if not sequence:
        raise ValueError(f"Protein sequence for {identifier!r} is empty.")
    if len(sequence) <= 3:
        raise ValueError(f"Protein sequence for {identifier!r} must be longer than 3 residues.")
    invalid = sorted(set(sequence) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(
            f"Protein sequence for {identifier!r} has unsupported amino acids: "
            f"{', '.join(invalid)}"
        )
    return sequence


def _parse_fasta_lines(lines: Iterable[str], source: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    sequence_parts: list[str] = []

    def save_record() -> None:
        if header is None:
            return
        identifier = header.split()[0] if header.split() else ""
        if not identifier:
            raise ValueError(f"Empty FASTA header in {source}.")
        sequence = _validate_sequence("".join(sequence_parts), identifier)
        records.append((identifier, sequence))

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            save_record()
            header = line[1:].strip()
            if not header:
                raise ValueError(f"Empty FASTA header on line {line_number} in {source}.")
            sequence_parts = []
        elif header is None:
            raise ValueError(
                f"Sequence data appears before the first FASTA header "
                f"on line {line_number} in {source}."
            )
        else:
            sequence_parts.append(line)
    save_record()
    if not records:
        raise ValueError(f"No FASTA records found in {source}.")
    return records


def read_fasta(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return _parse_fasta_lines(handle, str(path))


def parse_single_sequence(value: str) -> tuple[str, str]:
    path = Path(value).expanduser()
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        records = read_fasta(path)
        if len(records) != 1:
            raise ValueError("The --sequence FASTA file must contain exactly one protein record.")
        return records[0]

    if value.startswith(">"):
        records = _parse_fasta_lines(value.splitlines(), "inline FASTA input")
        if len(records) != 1:
            raise ValueError("Inline FASTA input must contain exactly one protein record.")
        return records[0]
    if ":" in value:
        identifier, sequence = value.split(":", 1)
    elif len(value.strip().split()) > 1:
        identifier, sequence = value.strip().split(None, 1)
    else:
        identifier, sequence = "protein", value
    identifier = identifier.strip()
    if not identifier:
        raise ValueError("A non-empty protein identifier is required.")
    return identifier, _validate_sequence(sequence, identifier)


def parse_amino_acid_probabilities(value: str | None) -> dict[str, float]:
    if value is None:
        return {amino_acid: 1.0 / len(AMINO_ACIDS) for amino_acid in AMINO_ACIDS}
    try:
        supplied = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("--prob-AA must be a JSON object of amino-acid probabilities.") from exc
    if not isinstance(supplied, dict) or not supplied:
        raise ValueError("--prob-AA must be a non-empty JSON object.")

    probabilities = {amino_acid: 0.0 for amino_acid in AMINO_ACIDS}
    for amino_acid, probability in supplied.items():
        if amino_acid not in probabilities:
            raise ValueError(f"Unsupported amino acid in --prob-AA: {amino_acid!r}.")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise ValueError(f"Probability for {amino_acid} must be a finite non-negative number.")
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0:
            raise ValueError(f"Probability for {amino_acid} must be a finite non-negative number.")
        probabilities[amino_acid] = probability

    total = sum(probabilities.values())
    if total <= 0:
        raise ValueError("--prob-AA probabilities must sum to a positive value.")
    if sum(probability > 0 for probability in probabilities.values()) < 2:
        raise ValueError("--prob-AA must assign positive probability to at least two amino acids.")
    return {amino_acid: probability / total for amino_acid, probability in probabilities.items()}


def objective_tuple(
    scores: tuple[float, float, float], preserve_ddg: bool = False
) -> tuple[float, float, float]:
    soluble_probability, esm_nll, janus_ddg = scores
    ddg_objective = abs(janus_ddg) if preserve_ddg else -janus_ddg
    return -soluble_probability, esm_nll, ddg_objective


def pareto_ranks_and_crowding(
    candidates: list[Candidate],
    scores: dict[str, tuple[float, float, float]],
    preserve_ddg: bool = False,
) -> tuple[dict[str, int], dict[str, float]]:
    if not candidates:
        return {}, {}
    objectives = np.asarray(
        [objective_tuple(scores[item.sequence], preserve_ddg) for item in candidates],
        dtype=float,
    )
    fronts = NonDominatedSorting().do(objectives)
    ranks: dict[str, int] = {}
    crowding: dict[str, float] = {}
    for rank, front in enumerate(fronts):
        for item_index in front:
            ranks[candidates[int(item_index)].sequence] = rank
        if len(front) <= 2:
            for item_index in front:
                crowding[candidates[int(item_index)].sequence] = math.inf
            continue
        distances = np.zeros(len(front), dtype=float)
        front_values = objectives[front]
        for objective_index in range(objectives.shape[1]):
            order = np.argsort(front_values[:, objective_index])
            distances[order[0]] = math.inf
            distances[order[-1]] = math.inf
            span = front_values[order[-1], objective_index] - front_values[order[0], objective_index]
            if span == 0:
                continue
            for position in range(1, len(order) - 1):
                distances[order[position]] += (
                    front_values[order[position + 1], objective_index]
                    - front_values[order[position - 1], objective_index]
                ) / span
        for local_index, item_index in enumerate(front):
            crowding[candidates[int(item_index)].sequence] = float(distances[local_index])
    return ranks, crowding


def _tournament(
    population: list[Candidate],
    ranks: dict[str, int],
    crowding: dict[str, float],
    rng: random.Random,
) -> Candidate:
    if len(population) == 1:
        return population[0]
    first, second = rng.sample(population, 2)
    first_key = (ranks[first.sequence], -crowding[first.sequence])
    second_key = (ranks[second.sequence], -crowding[second.sequence])
    if first_key < second_key:
        return first
    if second_key < first_key:
        return second
    return rng.choice((first, second))


def _crossover(
    first: Candidate,
    second: Candidate,
    wildtype: str,
    fixed_positions: set[int],
    identifier: str,
    rng: random.Random,
    restore_fixed_positions: bool = True,
) -> tuple[Candidate, Candidate]:
    length = len(wildtype)
    if length < 4:
        return first, second

    left, right = sorted(rng.sample(range(1, length), 2))
    while right - left < 2:
        left, right = sorted(rng.sample(range(1, length), 2))

    first_child = list(first.sequence)
    second_child = list(second.sequence)
    first_child[left:right] = second.sequence[left:right]
    second_child[left:right] = first.sequence[left:right]
    if restore_fixed_positions:
        for position in fixed_positions:
            first_child[position] = wildtype[position]
            second_child[position] = wildtype[position]

    first_sequence = "".join(first_child)
    second_sequence = "".join(second_child)
    return (
        Candidate(first_sequence, candidate_id(identifier, wildtype, first_sequence)),
        Candidate(second_sequence, candidate_id(identifier, wildtype, second_sequence)),
    )


def _mutate(
    candidate: Candidate,
    wildtype: str,
    fixed_positions: set[int],
    mutation_rate: float,
    amino_acid_probabilities: dict[str, float],
    identifier: str,
    rng: random.Random,
) -> Candidate:
    sequence = list(candidate.sequence)
    for position, current_amino_acid in enumerate(sequence):
        if position in fixed_positions or rng.random() >= mutation_rate:
            continue
        alternatives = [amino_acid for amino_acid in AMINO_ACIDS if amino_acid != current_amino_acid]
        weights = [amino_acid_probabilities[amino_acid] for amino_acid in alternatives]
        if sum(weights) == 0:
            continue
        sequence[position] = rng.choices(alternatives, weights=weights, k=1)[0]
    mutated_sequence = "".join(sequence)
    return Candidate(
        mutated_sequence,
        candidate_id(identifier, wildtype, mutated_sequence),
    )


def _survivors(
    candidates: list[Candidate],
    scores: dict[str, tuple[float, float, float]],
    wildtype: str,
    elite_count: int,
    nonbest_count: int,
    random_nonbest: bool,
    preserve_ddg: bool,
    rng: random.Random,
) -> list[Candidate]:
    ranks, crowding = pareto_ranks_and_crowding(candidates, scores, preserve_ddg)
    ordered = sorted(
        candidates,
        key=lambda item: (
            ranks[item.sequence],
            -crowding[item.sequence],
            sum(a != b for a, b in zip(wildtype, item.sequence)),
            item.identifier,
        ),
    )
    cap = elite_count + nonbest_count
    if len(ordered) <= cap:
        return ordered
    if not random_nonbest:
        return ordered[:cap]
    elite = ordered[:elite_count]
    remainder = ordered[elite_count:]
    random_count = min(nonbest_count, len(remainder))
    return elite + rng.sample(remainder, random_count)


def run_optimization(
    identifier: str,
    wildtype: str,
    initial_sequences: list[str],
    fixed_positions: set[int],
    rounds: int,
    additional_rounds: int,
    mutation_rate: float,
    amino_acid_probabilities: dict[str, float],
    score_many: Callable[[list[str]], dict[str, tuple[float, float, float]]],
    history_path: Path,
    seed: int = 1,
    elite_count: int = 200,
    nonbest_count: int = 100,
    preserve_ddg: bool = False,
    report_scorer_times: Callable[[str], None] | None = None,
) -> tuple[list[Candidate], dict[str, tuple[float, float, float]]]:
    rng = random.Random(seed)
    cache = _read_history(history_path)
    unique_initial: dict[str, Candidate] = {}
    for sequence in initial_sequences:
        if len(sequence) != len(wildtype):
            raise ValueError("All starting sequences must have the same length as the wild type.")
        unique_initial.setdefault(
            sequence, Candidate(sequence, candidate_id(identifier, wildtype, sequence))
        )
    population = list(unique_initial.values())
    if not population:
        raise ValueError("At least one starting sequence is required.")

    def score_missing(sequences: list[str]) -> None:
        missing = [sequence for sequence in sequences if sequence not in cache]
        if not missing:
            return
        new_scores = score_many(missing)
        absent = set(missing) - set(new_scores)
        if absent:
            raise RuntimeError(f"Scorers did not return scores for {len(absent)} sequences.")
        for sequence in missing:
            values = new_scores[sequence]
            if len(values) != 3:
                raise RuntimeError(f"Scorers returned an incomplete score tuple for {sequence}.")
            cache[sequence] = tuple(float(value) for value in values)

    score_missing([item.sequence for item in population])
    population = _survivors(
        population,
        cache,
        wildtype,
        elite_count,
        nonbest_count,
        random_nonbest=True,
        preserve_ddg=preserve_ddg,
        rng=rng,
    )
    _write_history(history_path, identifier, wildtype, cache)
    if report_scorer_times is not None:
        report_scorer_times("Initial population")

    total_rounds = rounds + additional_rounds
    for round_index in range(total_rounds):
        ranks, crowding = pareto_ranks_and_crowding(population, cache, preserve_ddg)
        offspring_by_sequence: dict[str, Candidate] = {}
        offspring_count = 0
        while offspring_count < len(population):
            first = _tournament(population, ranks, crowding, rng)
            second = _tournament(population, ranks, crowding, rng)
            children = _crossover(
                first,
                second,
                wildtype,
                fixed_positions,
                identifier,
                rng,
                restore_fixed_positions=round_index > 0,
            )
            for child in children:
                if offspring_count >= len(population):
                    break
                child = _mutate(
                    child,
                    wildtype,
                    fixed_positions,
                    mutation_rate,
                    amino_acid_probabilities,
                    identifier,
                    rng,
                )
                offspring_by_sequence.setdefault(child.sequence, child)
                offspring_count += 1

        combined = {item.sequence: item for item in population}
        combined.update(offspring_by_sequence)
        if round_index == 0:
            combined = _restore_and_deduplicate_population(
                combined.values(), identifier, wildtype, fixed_positions
            )
        missing_count = sum(sequence not in cache for sequence in combined)
        score_missing(list(combined))

        refinement = round_index >= rounds
        population = _survivors(
            list(combined.values()),
            cache,
            wildtype,
            elite_count,
            nonbest_count,
            random_nonbest=not refinement,
            preserve_ddg=preserve_ddg,
            rng=rng,
        )
        _write_history(history_path, identifier, wildtype, cache)
        phase = "refinement" if refinement else "evolution"
        print(
            f"Round {round_index + 1}/{total_rounds} ({phase}): "
            f"scored {missing_count} new sequences; "
            f"population {len(population)}"
        )
        if report_scorer_times is not None:
            report_scorer_times(f"Round {round_index + 1}/{total_rounds} ({phase})")

    return population, cache


def write_outputs(
    identifier: str,
    wildtype: str,
    population: list[Candidate],
    scores: dict[str, tuple[float, float, float]],
    outdir: Path,
    job_name: str,
    esm3_per_residue_scores: dict[str, dict[int, float]],
    preserve_ddg: bool = False,
) -> tuple[Path, Path]:
    ranks, _crowding = pareto_ranks_and_crowding(population, scores, preserve_ddg)
    ordered = sorted(
        population,
        key=lambda item: (
            ranks[item.sequence],
            sum(a != b for a, b in zip(wildtype, item.sequence)),
            item.identifier,
        ),
    )
    outdir.mkdir(parents=True, exist_ok=True)
    safe_identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier)
    prefix = f"{job_name}_" if job_name else ""
    fasta_path = outdir / f"{prefix}{safe_identifier}_results.fasta"
    csv_path = outdir / f"{prefix}{safe_identifier}_results.csv"

    with fasta_path.open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(f">{item.identifier}\n")
            handle.write(item.sequence + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "ID",
                "Pareto_Front",
                "Sequence",
                "DeepSolNet_Solubility_Probability",
                "ESM3_NLL",
                "ESM3_NLL_Per_Residue",
                "JanusDDG_DeltaDeltaG",
            ]
        )
        for item in ordered:
            residue_scores = esm3_per_residue_scores.get(item.sequence)
            if residue_scores is None:
                raise RuntimeError(
                    f"Per-residue ESM3 NLL scores are missing for {item.sequence}."
                )
            expected_positions = {
                position + 1
                for position, (wildtype_aa, candidate_aa) in enumerate(
                    zip(wildtype, item.sequence, strict=True)
                )
                if wildtype_aa != candidate_aa
            }
            if set(residue_scores) != expected_positions:
                raise RuntimeError(
                    f"Per-residue ESM3 NLL positions do not match mutations for {item.sequence}."
                )
            residue_score_json = json.dumps(
                [
                    {
                        "position": position,
                        "mutation": (
                            f"{wildtype[position - 1]}{position}"
                            f"{item.sequence[position - 1]}"
                        ),
                        "nll": nll,
                    }
                    for position, nll in sorted(residue_scores.items())
                ],
                separators=(",", ":"),
            )
            soluble_probability, esm3_nll, janus_ddg = scores[item.sequence]
            writer.writerow(
                [
                    item.identifier,
                    ranks[item.sequence] + 1,
                    item.sequence,
                    soluble_probability,
                    esm3_nll,
                    residue_score_json,
                    janus_ddg,
                ]
            )
    return fasta_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Structure-guided multiobjective protein sequence optimization."
    )
    sequence_input = parser.add_mutually_exclusive_group(required=True)
    sequence_input.add_argument(
        "--sequence",
        help="Wild-type ID:SEQUENCE, ID SEQUENCE, inline FASTA, or single-record FASTA path",
    )
    sequence_input.add_argument(
        "--sequences",
        type=Path,
        help="FASTA path: first record is wild type; later records seed the population",
    )
    parser.add_argument("--structure", type=Path, required=True, help="Wild-type PDB or mmCIF")
    parser.add_argument(
        "--mut-rate",
        "--mutation-rate",
        type=float,
        default=0.3,
        help="Probability of mutating each non-fixed residue (default: 0.3)",
    )
    parser.add_argument(
        "--prob-AA",
        "--prob-aa",
        dest="prob_aa",
        help='JSON map of amino-acid target weights, e.g. \'{"A": 0.6, "D": 0.2, "R": 0.2}\'',
    )
    parser.add_argument("--elite-pop", type=int, default=200, help="Elite survivor count (default: 200)")
    parser.add_argument(
        "--nonbest-pop",
        type=int,
        default=100,
        help="Additional random survivors during evolution (default: 100)",
    )
    parser.add_argument("--rounds", type=int, default=200, help="Evolutionary rounds (default: 200)")
    parser.add_argument(
        "--additional-rounds",
        type=int,
        default=0,
        help="Strict-elitism refinement rounds after --rounds (default: 0)",
    )
    parser.add_argument(
        "--fixed-residues",
        default="",
        help="1-based fixed positions, separated by commas or spaces",
    )
    parser.add_argument(
        "--preserve-ddg",
        action="store_true",
        help="Minimize absolute JanusDDG instead of maximizing predicted JanusDDG",
    )
    parser.add_argument("--outdir", type=Path, default=Path.cwd(), help="Final output directory")
    parser.add_argument("--immdir", type=Path, default=Path.cwd(), help="Intermediate/history directory")
    parser.add_argument("--job-name", "--job_name", default="", help="Output subdirectory and filename prefix")
    parser.add_argument("--chain-id", default="detect", help="Structure chain ID, or 'detect'")
    parser.add_argument("--cpu-only", action="store_true", help="Run compatible inference on CPU")
    parser.add_argument(
        "--janus-cpu-only",
        action="store_true",
        help="Run JanusDDG on CPU while other scorers use the automatically selected device",
    )
    parser.add_argument(
        "--esm3-batch-size",
        type=int,
        default=32,
        help="Sequences per ESM3 forward pass; reduce if GPU memory is insufficient (default: 32)",
    )
    parser.add_argument(
        "--janus-embedding-batch-size",
        type=int,
        default=8,
        help="Sequences per JanusDDG ESM2 embedding pass (default: 8)",
    )
    parser.add_argument(
        "--janus-prediction-batch-size",
        type=int,
        default=16,
        help="Candidates per JanusDDG prediction batch (default: 16)",
    )
    parser.add_argument(
        "--deepsol-embedding-batch-size",
        type=int,
        default=5,
        help="Sequences per DeepSolNet ESMC embedding pass (default: 5)",
    )
    parser.add_argument(
        "--deepsol-prediction-batch-size",
        type=int,
        default=5,
        help="Sequences per DeepSolNet classifier prediction batch (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=parse_seed,
        default=1,
        help="Integer seed or 'random' (default: 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"Using evolutionary seed: {args.seed}", flush=True)
    if args.rounds < 1:
        raise SystemExit("--rounds must be at least 1.")
    if args.esm3_batch_size < 1:
        raise SystemExit("--esm3-batch-size must be at least 1.")
    if args.janus_embedding_batch_size < 1:
        raise SystemExit("--janus-embedding-batch-size must be at least 1.")
    if args.janus_prediction_batch_size < 1:
        raise SystemExit("--janus-prediction-batch-size must be at least 1.")
    if args.deepsol_embedding_batch_size < 1:
        raise SystemExit("--deepsol-embedding-batch-size must be at least 1.")
    if args.deepsol_prediction_batch_size < 1:
        raise SystemExit("--deepsol-prediction-batch-size must be at least 1.")
    if args.additional_rounds < 0:
        raise SystemExit("--additional-rounds cannot be negative.")
    if not 0 <= args.mut_rate <= 1:
        raise SystemExit("--mut-rate must be between 0 and 1.")
    if args.elite_pop < 1:
        raise SystemExit("--elite-pop must be at least 1.")
    if args.nonbest_pop < 0:
        raise SystemExit("--nonbest-pop cannot be negative.")
    structure_path = args.structure.expanduser()
    if not structure_path.is_file():
        raise SystemExit(f"Structure file not found: {structure_path}")

    probabilities = parse_amino_acid_probabilities(args.prob_aa)
    if args.sequence is not None:
        identifier, wildtype = parse_single_sequence(args.sequence)
        initial_sequences = [wildtype]
    else:
        records = read_fasta(args.sequences.expanduser())
        identifier, wildtype = records[0]
        initial_sequences = [sequence for _, sequence in records]

    fixed_positions = parse_fixed_residues(args.fixed_residues, len(wildtype))
    for sequence in initial_sequences:
        if len(sequence) != len(wildtype):
            raise ValueError("All starting sequences must have the same length as the wild type.")

    job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.job_name.strip())
    outdir = args.outdir.expanduser()
    immdir = args.immdir.expanduser()
    if job_name:
        outdir /= job_name
        immdir /= job_name
    safe_identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier)
    history_prefix = f"{job_name}_" if job_name else ""
    history_path = immdir / f"{history_prefix}{safe_identifier}-history.csv"

    scorers = ModelScorers(
        structure_path,
        wildtype,
        args.chain_id,
        args.cpu_only,
        immdir,
        job_name,
        janus_cpu_only=args.janus_cpu_only,
        esm3_batch_size=args.esm3_batch_size,
        janus_embedding_batch_size=args.janus_embedding_batch_size,
        janus_prediction_batch_size=args.janus_prediction_batch_size,
        deepsol_embedding_batch_size=args.deepsol_embedding_batch_size,
        deepsol_prediction_batch_size=args.deepsol_prediction_batch_size,
    )

    def score_many(sequences: list[str]) -> dict[str, tuple[float, float, float]]:
        return scorers.score_many(wildtype, sequences)

    population, scores = run_optimization(
        identifier=identifier,
        wildtype=wildtype,
        initial_sequences=initial_sequences,
        fixed_positions=fixed_positions,
        rounds=args.rounds,
        additional_rounds=args.additional_rounds,
        mutation_rate=args.mut_rate,
        amino_acid_probabilities=probabilities,
        score_many=score_many,
        history_path=history_path,
        seed=args.seed,
        elite_count=args.elite_pop,
        nonbest_count=args.nonbest_pop,
        preserve_ddg=args.preserve_ddg,
        report_scorer_times=scorers.report_timings,
    )
    final_sequences = [item.sequence for item in population]
    print("Computing per-residue ESM3 NLL for the final population...", flush=True)
    final_esm3_scores, final_residue_scores = (
        scorers.esm3.score_many_with_residue_scores(final_sequences)
    )
    for sequence, recomputed_score in zip(
        final_sequences, final_esm3_scores, strict=True
    ):
        cached_score = scores[sequence][1]
        if not math.isclose(recomputed_score, cached_score, rel_tol=1e-5, abs_tol=1e-4):
            raise RuntimeError(
                f"Recomputed ESM3 NLL for {sequence} does not match the cached score. "
                "Use a fresh history file if model or scoring settings changed."
            )
    esm3_per_residue_scores = dict(
        zip(final_sequences, final_residue_scores, strict=True)
    )
    fasta_path, csv_path = write_outputs(
        identifier,
        wildtype,
        population,
        scores,
        outdir,
        job_name,
        preserve_ddg=args.preserve_ddg,
        esm3_per_residue_scores=esm3_per_residue_scores,
    )
    print(f"Wrote {fasta_path}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
