"""Genome schema and genetic operators for the first GA run.

The genome is deliberately small: three retrieval settings, with chunking
fixed at the 512/0 corpus for this run. ``alpha`` is the dense weight in
reciprocal rank fusion: 1.0 is dense only, 0.0 is BM25 only.

The domains in ADR 0002 are enforced here, at the boundary where a genome is
constructed. The general pipeline loader also serves demo configs, so it
intentionally accepts a wider ``top_k`` range.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ragopt.scoring import genome_id as _genome_id

TOP_K_VALUES = tuple(range(5, 11))
DEPTH_VALUES = (10, 20, 50, 100)
ALPHA_MIN = 0.0
ALPHA_MAX = 1.0
ALPHA_DECIMALS = 4
ALPHA_SIGMA = 0.15
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8
TOURNAMENT_K = 3
ELITISM = 2
DEFAULT_SEED = 20261207


@dataclass(frozen=True, slots=True)
class Genome:
    """One point in the ADR 0002 search space."""

    top_k: int
    candidate_depth: int
    alpha: float

    def __post_init__(self) -> None:
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
            raise ValueError(f"top_k must be an integer in {TOP_K_VALUES}, got {self.top_k!r}")
        if self.top_k not in TOP_K_VALUES:
            raise ValueError(f"top_k must be one of {TOP_K_VALUES}, got {self.top_k}")

        if not isinstance(self.candidate_depth, int) or isinstance(self.candidate_depth, bool):
            raise ValueError(
                f"candidate_depth must be an integer in {DEPTH_VALUES}, "
                f"got {self.candidate_depth!r}"
            )
        if self.candidate_depth not in DEPTH_VALUES:
            raise ValueError(
                f"candidate_depth must be one of {DEPTH_VALUES}, got {self.candidate_depth}"
            )

        if not isinstance(self.alpha, (int, float)) or isinstance(self.alpha, bool):
            raise ValueError(
                f"alpha must be a number in [{ALPHA_MIN}, {ALPHA_MAX}], got {self.alpha!r}"
            )
        alpha = round(float(self.alpha), ALPHA_DECIMALS)
        if not math.isfinite(alpha) or not ALPHA_MIN <= alpha <= ALPHA_MAX:
            raise ValueError(f"alpha must be in [{ALPHA_MIN}, {ALPHA_MAX}], got {self.alpha}")
        object.__setattr__(self, "alpha", alpha)

    def canonical(self) -> dict[str, int | float]:
        """Return the canonical genome JSON object used by IDs and caches."""
        return {
            "top_k": self.top_k,
            "candidate_depth": self.candidate_depth,
            "alpha": self.alpha,
        }

    def genome_id(self) -> str:
        return _genome_id(self.canonical())

    @classmethod
    def baseline(cls) -> Genome:
        """The ADR 0002 baseline: 10 passages, depth 100, dense only."""
        return cls(top_k=10, candidate_depth=100, alpha=1.0)

    @classmethod
    def random(cls, rng: random.Random) -> Genome:
        return cls(
            top_k=rng.choice(TOP_K_VALUES),
            candidate_depth=rng.choice(DEPTH_VALUES),
            alpha=rng.uniform(ALPHA_MIN, ALPHA_MAX),
        )


def _check_rate(rate: float, name: str) -> None:
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {rate}")


def crossover(
    parent_a: Genome,
    parent_b: Genome,
    rng: random.Random,
    rate: float = CROSSOVER_RATE,
) -> Genome:
    """Uniform crossover: each gene comes from one parent.

    With probability ``rate`` the child mixes genes; otherwise it clones one
    parent. The clone can still be mutated by the caller.
    """
    _check_rate(rate, "crossover rate")
    if rng.random() >= rate:
        return parent_a if rng.random() < 0.5 else parent_b
    return Genome(
        top_k=rng.choice((parent_a.top_k, parent_b.top_k)),
        candidate_depth=rng.choice((parent_a.candidate_depth, parent_b.candidate_depth)),
        alpha=rng.choice((parent_a.alpha, parent_b.alpha)),
    )


def mutate(genome: Genome, rng: random.Random, rate: float = MUTATION_RATE) -> Genome:
    """Per-gene mutation: step ``top_k``, resample depth, jitter ``alpha``."""
    _check_rate(rate, "mutation rate")
    top_k = genome.top_k
    depth = genome.candidate_depth
    alpha = genome.alpha
    if rng.random() < rate:
        top_k = min(max(top_k + rng.choice((-1, 1)), TOP_K_VALUES[0]), TOP_K_VALUES[-1])
    if rng.random() < rate:
        depth = rng.choice(DEPTH_VALUES)
    if rng.random() < rate:
        alpha = min(max(alpha + rng.gauss(0.0, ALPHA_SIGMA), ALPHA_MIN), ALPHA_MAX)
    return Genome(top_k=top_k, candidate_depth=depth, alpha=alpha)


def tournament(
    population: Sequence[Genome],
    fitness_by_id: Mapping[str, float],
    rng: random.Random,
    k: int = TOURNAMENT_K,
) -> Genome:
    if not population:
        raise ValueError("tournament needs a non-empty population")
    if k < 1:
        raise ValueError(f"tournament k must be at least 1, got {k}")
    contenders = rng.sample(list(population), min(k, len(population)))
    return max(
        contenders, key=lambda genome: (fitness_by_id[genome.genome_id()], genome.genome_id())
    )


def initial_population(baseline: Genome, size: int, rng: random.Random) -> list[Genome]:
    """Seed the baseline, then draw unique random genomes until ``size``."""
    if size < 1:
        raise ValueError(f"population size must be at least 1, got {size}")
    population = [baseline]
    seen = {baseline.genome_id()}
    attempts = 0
    limit = max(size * 200, 1000)
    while len(population) < size and attempts < limit:
        attempts += 1
        candidate = Genome.random(rng)
        candidate_id = candidate.genome_id()
        if candidate_id not in seen:
            seen.add(candidate_id)
            population.append(candidate)
    if len(population) < size:
        raise RuntimeError(f"could not draw {size} unique genomes")
    return population


def next_population(
    population: Sequence[Genome],
    fitness_by_id: Mapping[str, float],
    size: int,
    rng: random.Random,
    *,
    elitism: int = ELITISM,
    tournament_k: int = TOURNAMENT_K,
    crossover_rate: float = CROSSOVER_RATE,
    mutation_rate: float = MUTATION_RATE,
) -> list[Genome]:
    """Carry the fittest genomes, then fill the rest by selection and variation.

    Duplicates are rejected by genome hash so a genome is evaluated at most
    once per run.
    """
    if not population:
        raise ValueError("next_population needs a non-empty population")
    if size < 1:
        raise ValueError(f"population size must be at least 1, got {size}")
    if elitism < 0 or elitism > size:
        raise ValueError(f"elitism must be in [0, {size}], got {elitism}")
    _check_rate(crossover_rate, "crossover rate")
    _check_rate(mutation_rate, "mutation rate")

    ordered = sorted(
        population,
        key=lambda genome: (-fitness_by_id[genome.genome_id()], genome.genome_id()),
    )
    next_generation = list(ordered[:elitism])
    seen = {genome.genome_id() for genome in next_generation}
    attempts = 0
    limit = max(size * 500, 2000)
    while len(next_generation) < size and attempts < limit:
        attempts += 1
        parent_a = tournament(population, fitness_by_id, rng, k=tournament_k)
        parent_b = tournament(population, fitness_by_id, rng, k=tournament_k)
        child = crossover(parent_a, parent_b, rng, rate=crossover_rate)
        child = mutate(child, rng, rate=mutation_rate)
        child_id = child.genome_id()
        if child_id not in seen:
            seen.add(child_id)
            next_generation.append(child)

    attempts = 0
    while len(next_generation) < size and attempts < limit:
        attempts += 1
        candidate = Genome.random(rng)
        candidate_id = candidate.genome_id()
        if candidate_id not in seen:
            seen.add(candidate_id)
            next_generation.append(candidate)
    if len(next_generation) < size:
        raise RuntimeError(f"could not fill a population of {size} unique genomes")
    return next_generation
