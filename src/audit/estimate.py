"""How many calls are left and what they will roughly cost, before spending anything."""

from __future__ import annotations

from dataclasses import dataclass

from audit.config import ExperimentConfig
from audit.models import TestCase
from audit.storage import Storage


@dataclass
class Estimate:
    model_key: str
    total_slots: int
    pending_calls: int
    input_tokens: float
    output_tokens: float
    cost_usd: float
    token_source: str  # "measured" once the database has real runs, else "heuristic"


def estimate(cfg: ExperimentConfig, cases: list[TestCase], storage: Storage) -> list[Estimate]:
    results = []
    for model_cfg in cfg.models:
        states = storage.slot_states(cfg.experiment_id, model_cfg.key)
        measured = storage.measured_tokens(cfg.experiment_id, model_cfg.key)
        pending = tokens_in = tokens_out = 0.0
        sources = set()
        for case in cases:
            for repeat in range(1, cfg.repeats + 1):
                state = states.get((case.id, repeat))
                if state and (state.has_ok or state.parse_failures >= cfg.runner.max_attempts):
                    continue
                pending += 1
                if case.language in measured:
                    tokens_in += measured[case.language]["input"]
                    tokens_out += measured[case.language]["output"]
                    sources.add("measured")
                else:
                    chars_per_token = cfg.estimate.chars_per_token.get(case.language, 3.0)
                    tokens_in += len(case.prompt) / chars_per_token
                    tokens_out += cfg.estimate.expected_output_tokens
                    sources.add("heuristic")
        price = model_cfg.price_per_mtok
        cost = tokens_in * price.input / 1e6 + tokens_out * price.output / 1e6
        results.append(
            Estimate(
                model_key=model_cfg.key,
                total_slots=len(cases) * cfg.repeats,
                pending_calls=int(pending),
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                cost_usd=cost,
                token_source="+".join(sorted(sources)) or "-",
            )
        )
    return results
