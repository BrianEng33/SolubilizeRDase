from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

try:
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
except ImportError as exc:
    raise SystemExit("Install pymoo in soluble_env1: python -m pip install pymoo") from exc


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_ROOT = PROJECT_ROOT / "models"


def parse_seed(value: str) -> int:
    if value.lower() == "random":
        return random.SystemRandom().getrandbits(64)
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "seed must be an integer or 'random'"
        ) from exc


@dataclass(frozen=True)
class Candidate:
    sequence: str
    identifier: str


def parse_sequence(value: str) -> tuple[str, str]:
    path = Path(value).expanduser()
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        records: list[tuple[str, str]] = []
        identifier = ""
        pieces: list[str] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if identifier:
                        records.append((identifier, "".join(pieces)))
                    identifier = line[1:].split()[0]
                    pieces = []
                else:
                    pieces.append(line)
        if identifier:
            records.append((identifier, "".join(pieces)))
        if len(records) != 1:
            raise ValueError("The input FASTA must contain exactly one protein record.")
        identifier, sequence = records[0]
    elif value.startswith(">") and "\n" in value:
        header, sequence = value[1:].split("\n", 1)
        identifier = header.strip().split()[0]
        sequence = "".join(sequence.split())
    elif ":" in value:
        identifier, sequence = value.split(":", 1)
    elif " " in value.strip():
        identifier, sequence = value.strip().split(None, 1)
    else:
        identifier, sequence = "protein", value

    sequence = re.sub(r"\s+", "", sequence).upper()
    if not identifier or not sequence:
        raise ValueError("Both a protein identifier and a non-empty sequence are required.")
    invalid = sorted(set(sequence) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(f"Unsupported amino acid symbols: {', '.join(invalid)}")
    return identifier, sequence


def candidate_id(identifier: str, wildtype: str, sequence: str) -> str:
    mutations = [
        f"{old}{index + 1}{new}"
        for index, (old, new) in enumerate(zip(wildtype, sequence))
        if old != new
    ]
    return identifier if not mutations else f"{identifier}-{'-'.join(mutations)}"


def parse_fixed_residues(value: str, length: int) -> set[int]:
    if not value.strip():
        return set()
    try:
        residues = {int(part) - 1 for part in re.split(r"[,\s]+", value.strip()) if part}
    except ValueError as exc:
        raise ValueError("Fixed residues must be comma- or space-separated 1-based indices.") from exc
    if any(index < 0 or index >= length for index in residues):
        raise ValueError(f"Fixed residue indices must be between 1 and {length}.")
    return residues


def objective_tuple(scores: tuple[float, float, float]) -> tuple[float, float, float]:
    soluble_probability, esm_nll, janus_ddg = scores
    return -soluble_probability, esm_nll, -janus_ddg


def pareto_ranks_and_crowding(
    candidates: list[Candidate], scores: dict[str, tuple[float, float, float]]
) -> tuple[dict[str, int], dict[str, float]]:
    objectives = np.asarray([objective_tuple(scores[item.sequence]) for item in candidates])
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
    parents: list[Candidate], ranks: dict[str, int], crowding: dict[str, float], rng: random.Random
) -> Candidate:
    first, second = rng.sample(parents, 2)
    first_key = (ranks[first.sequence], -crowding[first.sequence], first.identifier)
    second_key = (ranks[second.sequence], -crowding[second.sequence], second.identifier)
    return first if first_key <= second_key else second


def _crossover(
    first: Candidate,
    second: Candidate,
    wildtype: str,
    fixed: set[int],
    identifier: str,
    rng: random.Random,
) -> Candidate:
    if len(wildtype) < 2:
        return Candidate(wildtype, identifier)
    cut = rng.randrange(1, len(wildtype))
    sequence = list(first.sequence[:cut] + second.sequence[cut:])
    for index in fixed:
        sequence[index] = wildtype[index]
    result = "".join(sequence)
    return Candidate(result, candidate_id(identifier, wildtype, result))


def _mutants(
    candidate: Candidate,
    wildtype: str,
    mutable_positions: list[int],
    identifier: str,
    rng: random.Random,
) -> Iterable[Candidate]:
    if not mutable_positions:
        return
    position = rng.choice(mutable_positions)
    for amino_acid in AMINO_ACIDS:
        if amino_acid == candidate.sequence[position]:
            continue
        sequence = candidate.sequence[:position] + amino_acid + candidate.sequence[position + 1 :]
        yield Candidate(sequence, candidate_id(identifier, wildtype, sequence))


def _read_history(path: Path) -> dict[str, tuple[float, float, float]]:
    cache: dict[str, tuple[float, float, float]] = {}
    if not path.is_file():
        return cache
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                cache[row["Sequence"]] = (
                    float(row["DeepSolNet"]),
                    float(row["ESM3_NLL"]),
                    float(row["JanusDDG"]),
                )
            except (KeyError, ValueError):
                continue
    return cache


def _write_history(
    path: Path,
    identifier: str,
    wildtype: str,
    scores: dict[str, tuple[float, float, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Sequence", "DeepSolNet", "ESM3_NLL", "JanusDDG"])
        for sequence in sorted(scores):
            writer.writerow([candidate_id(identifier, wildtype, sequence), sequence, *scores[sequence]])


def _survivors(
    pool: list[Candidate],
    scores: dict[str, tuple[float, float, float]],
    wildtype: str,
    population_cap: int,
    elite_count: int,
    rng: random.Random,
) -> list[Candidate]:
    ranks, crowding = pareto_ranks_and_crowding(pool, scores)
    ordered = sorted(
        pool,
        key=lambda item: (
            ranks[item.sequence],
            -crowding[item.sequence],
            sum(a != b for a, b in zip(wildtype, item.sequence)),
            item.identifier,
        ),
    )
    if len(ordered) <= population_cap:
        return ordered
    elite = ordered[:elite_count]
    remainder = ordered[elite_count:]
    random_count = min(population_cap - len(elite), len(remainder))
    return elite + rng.sample(remainder, random_count)


def run_optimization(
    identifier: str,
    wildtype: str,
    fixed_positions: set[int],
    rounds: int,
    score_many: Callable[[list[str]], dict[str, tuple[float, float, float]]],
    history_path: Path,
    seed: int = 0,
    population_cap: int = 150,
    elite_count: int = 100,
    report_scorer_times: Callable[[str], None] | None = None,
) -> tuple[list[Candidate], dict[str, tuple[float, float, float]]]:
    rng = random.Random(seed)
    mutable_positions = [index for index in range(len(wildtype)) if index not in fixed_positions]
    if not mutable_positions:
        raise ValueError("At least one residue must be mutable.")

    cache = _read_history(history_path)
    population = [Candidate(wildtype, identifier)]
    for round_index in range(rounds):
        parents = list(population)
        pool_by_sequence = {item.sequence: item for item in parents}

        if len(parents) > 1:
            ranks, crowding = pareto_ranks_and_crowding(parents, cache)
            for _ in range(len(parents)):
                first = _tournament(parents, ranks, crowding, rng)
                second = _tournament(parents, ranks, crowding, rng)
                child = _crossover(first, second, wildtype, fixed_positions, identifier, rng)
                pool_by_sequence.setdefault(child.sequence, child)

        for item in list(pool_by_sequence.values()):
            for mutant in _mutants(item, wildtype, mutable_positions, identifier, rng):
                pool_by_sequence.setdefault(mutant.sequence, mutant)

        missing = [sequence for sequence in pool_by_sequence if sequence not in cache]
        if missing:
            cache.update(score_many(missing))
        unscored = set(pool_by_sequence) - set(cache)
        if unscored:
            raise RuntimeError(f"Scorers did not return scores for {len(unscored)} sequences.")

        population = _survivors(
            list(pool_by_sequence.values()), cache, wildtype, population_cap, elite_count, rng
        )
        _write_history(history_path, identifier, wildtype, cache)
        print(
            f"Round {round_index + 1}/{rounds}: "
            f"scored {len(missing)} new sequences; population {len(population)}"
        )
        if report_scorer_times is not None:
            report_scorer_times(f"Round {round_index + 1}/{rounds}")

    return population, cache


def _device(cpu_only: bool):
    import torch

    if cpu_only:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_structure_protein(structure_path: Path, chain_id: str):
    from esm.sdk.api import ESMProtein

    if structure_path.suffix.lower() not in {".cif", ".mmcif"}:
        return ESMProtein.from_pdb(str(structure_path), chain_id=chain_id)

    from biotite.structure.io import pdbx
    from esm.utils.structure.protein_chain import ProteinChain

    atom_array = pdbx.get_structure(
        pdbx.CIFFile.read(str(structure_path)),
        model=1,
        extra_fields=["b_factor"],
        use_author_fields=True,
    )
    selected_chain = atom_array.chain_id[0] if chain_id == "detect" else chain_id
    atom_array = atom_array[atom_array.chain_id == selected_chain]
    if len(atom_array) == 0:
        raise ValueError(f"Chain {selected_chain!r} was not found in {structure_path}.")
    protein_chain = ProteinChain.from_atomarray(atom_array, id=structure_path.stem)
    return ESMProtein.from_protein_chain(protein_chain)


class DeepSolNetScorer:
    def __init__(
        self,
        device,
        embedding_batch_size: int = 5,
        prediction_batch_size: int = 5,
    ):
        import torch
        from esm.models.esmc import ESMC
        from esm.sdk.api import ESMProtein, LogitsConfig
        from esm.utils.sampling import _BatchedESMProteinTensor

        if embedding_batch_size < 1:
            raise ValueError("DeepSolNet embedding batch size must be at least 1.")
        if prediction_batch_size < 1:
            raise ValueError("DeepSolNet prediction batch size must be at least 1.")
        self.torch = torch
        self.ESMProtein = ESMProtein
        self.LogitsConfig = LogitsConfig
        self._BatchedESMProteinTensor = _BatchedESMProteinTensor
        self.device = device
        self.embedding_batch_size = embedding_batch_size
        self.prediction_batch_size = prediction_batch_size
        root = MODEL_ROOT / "DeepSolNet"
        checkpoint = root / "data/models/solubility_model.pth"
        pointer = checkpoint.open("rb").read(64) if checkpoint.is_file() else b""
        if not checkpoint.is_file() or pointer.startswith(b"version https://git-lfs"):
            raise FileNotFoundError(
                f"DeepSolNet classifier weights are missing or are an LFS pointer: {checkpoint}"
            )
        sys.path.insert(0, str(root))
        try:
            from models import DeepSolNet
        except ImportError as exc:
            raise RuntimeError("DeepSolNet source is missing under models/DeepSolNet.") from exc
        self.classifier = DeepSolNet(960, 256, 2, 2, 0.3)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.classifier.load_state_dict(state)
        self.classifier.to(device).eval()
        self.embedding_model = ESMC.from_pretrained(
            "esmc_300m", device=device, use_flash_attn=False
        ).eval()

    def score_many(self, sequences: list[str]) -> list[float]:
        if not sequences:
            return []

        indices_by_length: dict[int, list[int]] = {}
        for index, sequence in enumerate(sequences):
            indices_by_length.setdefault(len(sequence), []).append(index)

        embeddings = {}
        predictions = [0.0] * len(sequences)
        with self.torch.inference_mode():
            for indices in indices_by_length.values():
                for start in range(0, len(indices), self.embedding_batch_size):
                    batch_indices = indices[start : start + self.embedding_batch_size]
                    encoded_sequences = []
                    for index in batch_indices:
                        encoded = self.embedding_model.encode(
                            self.ESMProtein(sequence=sequences[index])
                        ).sequence
                        if encoded is None:
                            raise RuntimeError("ESMC did not encode a candidate sequence.")
                        encoded_sequences.append(encoded)

                    batch = self._BatchedESMProteinTensor(
                        sequence=self.torch.stack(encoded_sequences)
                    )
                    result = self.embedding_model.logits(
                        batch, self.LogitsConfig(sequence=True, return_embeddings=True)
                    )
                    batch_embeddings = result.embeddings
                    if batch_embeddings is None:
                        raise RuntimeError("ESMC did not return candidate embeddings.")
                    if batch_embeddings.shape[0] != len(batch_indices):
                        raise RuntimeError(
                            "ESMC returned embeddings for an unexpected batch size."
                        )
                    for index, embedding in zip(
                        batch_indices, batch_embeddings.unbind(0), strict=True
                    ):
                        embeddings[index] = embedding.cpu()

            for indices in indices_by_length.values():
                for start in range(0, len(indices), self.prediction_batch_size):
                    batch_indices = indices[start : start + self.prediction_batch_size]
                    batch_embeddings = self.torch.stack(
                        [embeddings[index] for index in batch_indices]
                    ).to(self.device).float()
                    logits = self.classifier(batch_embeddings)
                    if logits.shape[0] != len(batch_indices):
                        raise RuntimeError(
                            "DeepSolNet returned predictions for an unexpected batch size."
                        )
                    batch_predictions = self.torch.softmax(logits, dim=-1)[
                        :, 1
                    ].cpu().tolist()
                    for index, prediction in zip(
                        batch_indices, batch_predictions, strict=True
                    ):
                        predictions[index] = float(prediction)
        return predictions


class ESM3Scorer:
    def __init__(
        self,
        structure_path: Path,
        wildtype: str,
        chain_id: str,
        device,
        batch_size: int = 32,
    ):
        import torch
        import esm.pretrained as esm_pretrained
        import esm.utils.constants.esm3 as esm3_constants
        from esm.models.esm3 import ESM3, _BatchedESMProteinTensor
        from esm.sdk.api import ESMProtein, LogitsConfig
        from huggingface_hub import snapshot_download

        if batch_size < 1:
            raise ValueError("ESM3 batch size must be at least 1.")

        self.torch = torch
        self.ESMProtein = ESMProtein
        self.LogitsConfig = LogitsConfig
        self._BatchedESMProteinTensor = _BatchedESMProteinTensor
        self.wildtype = wildtype
        self.batch_size = batch_size
        if device.type == "mps":
            device = torch.device("cpu")
        self.device = device
        self.root = MODEL_ROOT / "esm3-sm-open-v1"
        expected = [
            "data/weights/esm3_sm_open_v1.pth",
            "data/weights/esm3_structure_encoder_v0.pth",
        ]
        if not all((self.root / item).is_file() for item in expected):
            snapshot_download(
                repo_id="biohub/esm3-sm-open-v1",
                local_dir=self.root,
                allow_patterns=expected,
            )
        structure = load_structure_protein(structure_path, chain_id)
        if structure.sequence is None or len(structure.sequence) != len(wildtype):
            raise ValueError(
                "The selected structure chain and input sequence must have the same residue count."
            )
        if structure.sequence.replace("X", "") != wildtype.replace("X", ""):
            raise ValueError("The selected structure chain sequence does not match the FASTA sequence.")
        self.coordinates = structure.coordinates

        original_data_root = esm_pretrained.data_root
        original_constants_data_root = esm3_constants.data_root
        esm_pretrained.data_root = lambda _model: self.root
        esm3_constants.data_root = lambda _model: self.root
        try:
            self.model = ESM3.from_pretrained("esm3_sm_open_v1", device=device).eval()
            if device.type == "cpu":
                self.model = self.model.float()
            self.model.get_structure_encoder()
        finally:
            esm_pretrained.data_root = original_data_root
            esm3_constants.data_root = original_constants_data_root

        structure_prompt = ESMProtein(sequence=wildtype, coordinates=self.coordinates)
        with torch.inference_mode():
            self.structure_template = self.model.encode(structure_prompt)
            secondary_logits = self.model.logits(
                self.structure_template, LogitsConfig(secondary_structure=True)
            ).logits.secondary_structure
            if secondary_logits is None:
                raise RuntimeError("ESM3 did not return secondary-structure logits.")
            secondary_tokens = secondary_logits[0].argmax(dim=-1)[1:-1]
            self.secondary_structure = self.model.tokenizers.secondary_structure.decode(
                secondary_tokens
            )
            if len(self.secondary_structure) != len(wildtype):
                raise RuntimeError(
                    "ESM3 secondary-structure output has an unexpected length."
                )
            encoded_secondary_structure = self.model.encode(
                ESMProtein(secondary_structure=self.secondary_structure)
            )
            if encoded_secondary_structure.secondary_structure is None:
                raise RuntimeError("ESM3 did not encode the secondary-structure track.")
            if (
                self.structure_template.structure is None
                or self.structure_template.coordinates is None
            ):
                raise RuntimeError("ESM3 did not encode the supplied structure.")
            self.structure_template.secondary_structure = (
                encoded_secondary_structure.secondary_structure
            )

    def score_many(self, sequences: list[str]) -> list[float]:
        return self._score_many(sequences, include_residue_scores=False)[0]

    def score_many_with_residue_scores(
        self, sequences: list[str]
    ) -> tuple[list[float], list[dict[int, float]]]:
        return self._score_many(sequences, include_residue_scores=True)

    def _score_many(
        self, sequences: list[str], include_residue_scores: bool
    ) -> tuple[list[float], list[dict[int, float]]]:
        scores = [0.0] * len(sequences)
        residue_scores: list[dict[int, float]] = [{} for _ in sequences]
        pending: list[tuple[int, str, list[int]]] = []
        tokenizers = self.model.tokenizers
        for index, sequence in enumerate(sequences):
            if len(sequence) != len(self.wildtype):
                raise ValueError(
                    "ESM3 candidates must have the same length as the wild-type sequence."
                )
            changed = [
                position
                for position, (wildtype_aa, candidate_aa) in enumerate(
                    zip(self.wildtype, sequence)
                )
                if wildtype_aa != candidate_aa
            ]
            if changed:
                pending.append((index, sequence, changed))

        def expand_track(track, batch_size: int):
            if track is None:
                return None
            return track.unsqueeze(0).expand((batch_size, *track.shape)).contiguous()

        with self.torch.inference_mode():
            for start in range(0, len(pending), self.batch_size):
                chunk = pending[start : start + self.batch_size]
                sequence_tensors = []
                for _, sequence, changed in chunk:
                    masked = list(sequence)
                    for position in changed:
                        masked[position] = "_"
                    encoded_sequence = self.model.encode(
                        self.ESMProtein(sequence="".join(masked))
                    ).sequence
                    if encoded_sequence is None:
                        raise RuntimeError("ESM3 did not encode a candidate sequence.")
                    sequence_tensors.append(encoded_sequence)

                batch_count = len(chunk)
                batch = self._BatchedESMProteinTensor(
                    sequence=self.torch.stack(sequence_tensors),
                    structure=expand_track(self.structure_template.structure, batch_count),
                    secondary_structure=expand_track(
                        self.structure_template.secondary_structure, batch_count
                    ),
                    coordinates=expand_track(self.structure_template.coordinates, batch_count),
                )
                output = self.model.logits(batch, self.LogitsConfig(sequence=True))
                sequence_logits = output.logits.sequence
                if sequence_logits is None:
                    raise RuntimeError("ESM3 did not return sequence logits.")
                if sequence_logits.shape[0] != batch_count:
                    raise RuntimeError("ESM3 returned logits for an unexpected batch size.")
                log_probs = self.torch.log_softmax(sequence_logits, dim=-1)
                batch_scores = []
                batch_residue_scores = []
                for batch_index, (_, sequence, changed) in enumerate(chunk):
                    positions = self.torch.tensor(
                        [position + 1 for position in changed],
                        dtype=self.torch.long,
                        device=self.device,
                    )
                    target_tokens = self.torch.tensor(
                        [
                            tokenizers.sequence.encode(
                                sequence[position], add_special_tokens=False
                            )[0]
                            for position in changed
                        ],
                        dtype=self.torch.long,
                        device=self.device,
                    )
                    residue_nlls = -log_probs[batch_index, positions, target_tokens]
                    batch_scores.append(residue_nlls.sum())
                    if include_residue_scores:
                        batch_residue_scores.append(residue_nlls)
                batch_values = self.torch.stack(batch_scores).cpu().tolist()
                if len(batch_values) != batch_count:
                    raise RuntimeError("ESM3 returned an unexpected number of scores.")
                if include_residue_scores:
                    flat_residue_values = self.torch.cat(batch_residue_scores).cpu().tolist()
                    if len(flat_residue_values) != sum(
                        len(changed) for _, _, changed in chunk
                    ):
                        raise RuntimeError(
                            "ESM3 returned an unexpected number of per-residue scores."
                        )
                else:
                    flat_residue_values = []

                residue_offset = 0
                for (original_index, _, changed), score in zip(
                    chunk, batch_values, strict=True
                ):
                    scores[original_index] = float(score)
                    if include_residue_scores:
                        residue_values = flat_residue_values[
                            residue_offset : residue_offset + len(changed)
                        ]
                        residue_scores[original_index] = {
                            position + 1: float(value)
                            for position, value in zip(
                                changed, residue_values, strict=True
                            )
                        }
                        residue_offset += len(changed)
        return scores, residue_scores


class JanusDDGScorer:
    def __init__(
        self,
        wildtype: str,
        immdir: Path,
        cpu_only: bool = False,
        job_name: str = "",
        embedding_batch_size: int = 8,
        prediction_batch_size: int = 16,
    ):
        if embedding_batch_size < 1:
            raise ValueError("JanusDDG embedding batch size must be at least 1.")
        if prediction_batch_size < 1:
            raise ValueError("JanusDDG prediction batch size must be at least 1.")
        self.wildtype = wildtype
        self.immdir = immdir
        self.cpu_only = cpu_only
        self.job_name = job_name
        self.embedding_batch_size = embedding_batch_size
        self.prediction_batch_size = prediction_batch_size
        self.phase_times = {"embedding_seconds": 0.0, "prediction_seconds": 0.0}
        self.source = MODEL_ROOT / "JanusDDG"
        if not (self.source / "models/JanusDDG_fine_tuned.pth").is_file():
            raise FileNotFoundError("JanusDDG checkpoint is missing under models/JanusDDG/models.")
        if not (self.source / "vendor/esm").is_dir():
            raise RuntimeError(
                "JanusDDG needs isolated Fair-ESM imports. Install it with "
                "python -m pip install --target models/JanusDDG/vendor --no-deps fair-esm==2.0.0."
            )

    def score_many(self, sequences: list[str]) -> list[float]:
        indexed_rows = []
        result_positions = []
        for index, sequence in enumerate(sequences):
            changes = [
                f"{old}{position + 1}{new}"
                for position, (old, new) in enumerate(zip(self.wildtype, sequence))
                if old != new
            ]
            if changes:
                identifier = f"variant_{index}"
                indexed_rows.append((identifier, self.wildtype, "_".join(changes)))
                result_positions.append((index, identifier))
        if not indexed_rows:
            return [0.0] * len(sequences)

        self.immdir.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.job_name}_" if self.job_name else ""
        input_path = self.immdir / f"{prefix}janusddg_input.csv"
        with input_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ID", "Sequence", "MTS"])
            writer.writerows(indexed_rows)
        output_path = self.immdir / f"{prefix}janusddg_output"
        output_path.mkdir(parents=True, exist_ok=True)
        embedding_cache_dir = self.immdir / f"{prefix}janusddg_esm2_wildtype_cache"
        env = dict(__import__("os").environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.source / "vendor"), str(self.source / "src"), env.get("PYTHONPATH", "")]
        )
        env["TORCH_HOME"] = str(self.source / "torch_cache")
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        script = "\n".join(
            [
                "import esm, inspect, json, torch, utils",
                "from model import Cross_Attention_DDG, apply_masked_pooling, SinusoidalPositionalEncoding, TransformerRegression",
                "from utils import load_model, process_and_predict, save_results",
                "required_janus_parameters = {'embedding_batch_size', 'prediction_batch_size', 'wildtype_embedding_cache_dir', 'return_timings'}",
                "missing_janus_parameters = required_janus_parameters.difference(inspect.signature(process_and_predict).parameters)",
                "if missing_janus_parameters:",
                "    raise RuntimeError(f'JanusDDG utility is outdated at {utils.__file__}; sync the updated models/JanusDDG/src/utils.py. Missing parameters: {sorted(missing_janus_parameters)}')",
                f"device = torch.device('cpu' if {self.cpu_only!r} else ('cuda' if torch.cuda.is_available() else 'cpu'))",
                "model_esm, alphabet = esm.pretrained.esm2_t33_650M_UR50D()",
                "model_esm = model_esm.to(device).eval()",
                "batch_converter = alphabet.get_batch_converter()",
                "model = load_model('JanusDDG_fine_tuned.pth', device)",
                f"predictions, _, timings = process_and_predict({str(input_path)!r}, model, model_esm, batch_converter, device, embedding_batch_size={self.embedding_batch_size}, prediction_batch_size={self.prediction_batch_size}, wildtype_embedding_cache_dir={str(embedding_cache_dir)!r}, return_timings=True)",
                f"save_results({str(input_path)!r}, predictions, results_dir={str(output_path)!r})",
                "print('JANUSDDG_TIMINGS=' + json.dumps(timings), flush=True)",
            ]
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=self.source,
            env=env,
            capture_output=True,
            text=True,
        )
        if completed.returncode:
            raise RuntimeError(f"JanusDDG inference failed:\n{completed.stderr[-4000:]}")
        timing_prefix = "JANUSDDG_TIMINGS="
        timing_lines = [
            line[len(timing_prefix) :]
            for line in completed.stdout.splitlines()
            if line.startswith(timing_prefix)
        ]
        if len(timing_lines) != 1:
            raise RuntimeError("JanusDDG did not report its embedding and prediction timings.")
        timings = json.loads(timing_lines[0])
        for key in self.phase_times:
            seconds = float(timings[key])
            if not math.isfinite(seconds) or seconds < 0:
                raise RuntimeError(f"JanusDDG reported an invalid {key} timing.")
            self.phase_times[key] += seconds

        result_path = output_path / f"Result_{input_path.name}"
        if not result_path.is_file():
            raise RuntimeError(f"JanusDDG did not create its expected output: {result_path}")
        predictions: dict[str, float] = {}
        with result_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                predictions[row["ID"]] = float(row["DDG_JanusDDG"])
        result = [0.0] * len(sequences)
        for index, identifier in result_positions:
            result[index] = predictions[identifier]
        return result


class ModelScorers:
    def __init__(
        self,
        structure: Path,
        wildtype: str,
        chain_id: str,
        cpu_only: bool,
        immdir: Path,
        job_name: str = "",
        janus_cpu_only: bool = False,
        esm3_batch_size: int = 32,
        janus_embedding_batch_size: int = 8,
        janus_prediction_batch_size: int = 16,
        deepsol_embedding_batch_size: int = 5,
        deepsol_prediction_batch_size: int = 5,
    ):
        if deepsol_embedding_batch_size < 1:
            raise ValueError("DeepSolNet embedding batch size must be at least 1.")
        if deepsol_prediction_batch_size < 1:
            raise ValueError("DeepSolNet prediction batch size must be at least 1.")
        if esm3_batch_size < 1:
            raise ValueError("ESM3 batch size must be at least 1.")
        device = _device(cpu_only)
        print(
            f"Loading local scorers on {device} "
            f"(DeepSolNet embedding batch size: {deepsol_embedding_batch_size}, "
            f"DeepSolNet prediction batch size: {deepsol_prediction_batch_size}, "
            f"ESM3 batch size: {esm3_batch_size}, "
            f"JanusDDG embedding batch size: {janus_embedding_batch_size}, "
            f"JanusDDG prediction batch size: {janus_prediction_batch_size})..."
        )
        self.deepsol = DeepSolNetScorer(
            device,
            embedding_batch_size=deepsol_embedding_batch_size,
            prediction_batch_size=deepsol_prediction_batch_size,
        )
        self.esm3 = ESM3Scorer(
            structure, wildtype, chain_id, device, batch_size=esm3_batch_size
        )
        self.janus = JanusDDGScorer(
            wildtype,
            immdir,
            cpu_only or janus_cpu_only,
            job_name,
            embedding_batch_size=janus_embedding_batch_size,
            prediction_batch_size=janus_prediction_batch_size,
        )
        self.scorer_times = {"DeepSolNet": 0.0, "ESM3": 0.0, "JanusDDG": 0.0}

    def _score_with_timer(
        self,
        name: str,
        score: Callable[[list[str]], list[float]],
        sequences: list[str],
    ) -> list[float]:
        started = time.perf_counter()
        try:
            return score(sequences)
        finally:
            self.scorer_times[name] += time.perf_counter() - started

    def score_many(self, wildtype: str, sequences: list[str]) -> dict[str, tuple[float, float, float]]:
        soluble = self._score_with_timer("DeepSolNet", self.deepsol.score_many, sequences)
        esm_nll = self._score_with_timer("ESM3", self.esm3.score_many, sequences)
        janus_ddg = self._score_with_timer("JanusDDG", self.janus.score_many, sequences)
        return {
            sequence: (float(soluble[index]), float(esm_nll[index]), float(janus_ddg[index]))
            for index, sequence in enumerate(sequences)
        }

    def report_timings(self, label: str) -> None:
        timings = self.scorer_times
        print(
            f"Scorer times ({label}): "
            f"DeepSolNet={timings['DeepSolNet']:.2f}s, "
            f"ESM3={timings['ESM3']:.2f}s, "
            f"JanusDDG={timings['JanusDDG']:.2f}s "
            f"(embedding/prep={self.janus.phase_times['embedding_seconds']:.2f}s, "
            f"prediction={self.janus.phase_times['prediction_seconds']:.2f}s)",
            flush=True,
        )
        self.scorer_times = {"DeepSolNet": 0.0, "ESM3": 0.0, "JanusDDG": 0.0}
        self.janus.phase_times = {"embedding_seconds": 0.0, "prediction_seconds": 0.0}


def write_outputs(
    identifier: str,
    wildtype: str,
    population: list[Candidate],
    scores: dict[str, tuple[float, float, float]],
    outdir: Path,
    job_name: str,
) -> tuple[Path, Path]:
    ranks, _crowding = pareto_ranks_and_crowding(population, scores)
    ordered = sorted(
        population,
        key=lambda item: (
            ranks[item.sequence],
            sum(a != b for a, b in zip(wildtype, item.sequence)),
            item.identifier,
        ),
    )
    outdir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier)
    prefix = f"{job_name}_" if job_name else ""
    fasta_path = outdir / f"{prefix}sol_{safe_id}.fasta"
    csv_path = outdir / f"{prefix}sol_{safe_id}.csv"
    with fasta_path.open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(f">{item.identifier}\n")
            handle.write(item.sequence + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ID", "Pareto_Front", "Sequence"])
        for item in ordered:
            writer.writerow([item.identifier, ranks[item.sequence] + 1, item.sequence])
    return fasta_path, csv_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structure-guided multiobjective protein solubilization.")
    parser.add_argument("sequence", help="Single-record FASTA path or ID:SEQUENCE string")
    parser.add_argument("structure", type=Path, help="Wild-type PDB or mmCIF structure")
    parser.add_argument("--rounds", type=int, required=True, help="Number of guided-mutation rounds")
    parser.add_argument("--fixed-residues", default="", help="Comma- or space-separated 1-based residue indices")
    parser.add_argument("--outdir", type=Path, default=Path.cwd(), help="Output directory (default: current directory)")
    parser.add_argument("--immdir", type=Path, default=Path.cwd(), help="Intermediate and history directory")
    parser.add_argument("--job-name", "--job_name", default="", help="Prefix for output files and subdirectories")
    parser.add_argument("--chain-id", default="detect", help="Structure chain ID, or 'detect' (default)")
    parser.add_argument("--cpu-only", action="store_true", help="Force all compatible scorers to CPU")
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
        default=0,
        help="Integer seed or 'random' for evolutionary operators (default: 0)",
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
    if not args.structure.is_file():
        raise SystemExit(f"Structure file not found: {args.structure}")
    identifier, wildtype = parse_sequence(args.sequence)
    fixed = parse_fixed_residues(args.fixed_residues, len(wildtype))
    job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.job_name.strip())
    outdir = args.outdir.expanduser()
    immdir = args.immdir.expanduser()
    if job_name:
        outdir /= job_name
        immdir /= job_name
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier)
    history_prefix = f"{job_name}_" if job_name else ""
    history_path = immdir / f"{history_prefix}{safe_id}-history.csv"
    scorers = ModelScorers(
        args.structure,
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
        identifier,
        wildtype,
        fixed,
        args.rounds,
        score_many,
        history_path,
        seed=args.seed,
        report_scorer_times=scorers.report_timings,
    )
    fasta_path, csv_path = write_outputs(
        identifier, wildtype, population, scores, outdir, job_name
    )
    print(f"Wrote {fasta_path}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


