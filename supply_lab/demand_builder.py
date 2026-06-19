"""Генераторы спроса для экспериментов."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import sim


@dataclass
class DemandConfig:
    preset: str = "game_default"
    base: float = 5.0
    jump_week: int = 5
    jump_value: float = 9.0
    multi_jumps: List[dict] = field(default_factory=list)
    stochastic_mu: float = 9.0
    stochastic_sigma: float = 2.0
    seed: int = 42
    horizon: int = 52
    tail_mode: str = "last"  # last | mu | base
    pulse_weeks: List[int] = field(default_factory=list)  # недели всплеска (pulse)
    ramp_weeks: int = 0  # длина плавного перехода (ramp)


def build_demand(
    config: DemandConfig,
    xlsx=None,
    rng: Optional[random.Random] = None,
) -> List[float]:
    preset = config.preset
    h = config.horizon

    if preset == "actual":
        if xlsx is None:
            raise ValueError("actual demand requires xlsx path")
        d = sim.load_demand_from_xlsx(xlsx)
        return _extend(d, h, config)

    if preset == "game_default":
        d = sim.default_demand()
        return _extend(d, h, config)

    if preset == "no_jump":
        d = sim.demand_no_jump()
        return _extend(d, h, config)

    if preset == "no_initial_bump":
        d = sim.demand_no_initial_bump()
        return _extend(d, h, config)

    if preset == "custom_jump":
        d = [config.base] * h
        if 1 <= config.jump_week <= h:
            for i in range(config.jump_week - 1, h):
                d[i] = config.jump_value
        return d

    if preset == "multi_jump":
        d = [config.base] * h
        for jump in sorted(config.multi_jumps, key=lambda x: x["week"]):
            w = int(jump["week"])
            val = float(jump["value"])
            if 1 <= w <= h:
                for i in range(w - 1, h):
                    d[i] = val
        return d

    if preset == "stochastic":
        rng = rng or random.Random(config.seed)
        d = []
        for w in range(1, h + 1):
            if w <= 4:
                d.append(5.0)
            else:
                d.append(max(1.0, round(config.stochastic_mu + rng.gauss(0, config.stochastic_sigma))))
        return d

    if preset == "constant":
        return [config.base] * h

    if preset == "jump_down":
        d = [config.jump_value] * h
        if 1 <= config.jump_week <= h:
            for i in range(config.jump_week - 1, h):
                d[i] = config.base
        return d

    if preset == "ramp_up":
        d = [config.base] * h
        start = config.jump_week - 1
        ramp_len = max(1, config.ramp_weeks)
        for i in range(ramp_len):
            w = start + i
            if w >= h:
                break
            t = (i + 1) / ramp_len
            d[w] = round(config.base + t * (config.jump_value - config.base))
        for i in range(start + ramp_len, h):
            d[i] = config.jump_value
        return d

    if preset == "pulse":
        d = [config.base] * h
        for w in config.pulse_weeks:
            if 1 <= w <= h:
                d[w - 1] = config.jump_value
        return d

    if preset == "volatile":
        rng = rng or random.Random(config.seed)
        d = []
        for w in range(1, h + 1):
            if w <= 4:
                d.append(config.base)
            else:
                d.append(max(1.0, round(config.stochastic_mu + rng.gauss(0, config.stochastic_sigma))))
        return d

    if preset == "low_plateau":
        return [config.base] * h

    raise ValueError(f"Unknown demand preset: {preset}")


def _extend(demand: Sequence[float], horizon: int, config: DemandConfig) -> List[float]:
    d = list(demand[:horizon])
    if len(d) >= horizon:
        return d
    if config.tail_mode == "mu":
        tail = config.stochastic_mu
    elif config.tail_mode == "base":
        tail = config.base
    else:
        tail = d[-1] if d else config.base
    d.extend([tail] * (horizon - len(d)))
    return d


def run_monte_carlo_demand(
    n_runs: int,
    policy,
    config: DemandConfig,
    params: Optional[dict] = None,
) -> dict:
    totals = []
    rng = random.Random(config.seed)
    for i in range(n_runs):
        cfg = DemandConfig(
            preset="stochastic",
            stochastic_mu=config.stochastic_mu,
            stochastic_sigma=config.stochastic_sigma,
            seed=config.seed + i,
            horizon=config.horizon,
        )
        demand = build_demand(cfg, rng=rng)
        res = sim.simulate(demand, policy, scenario="monte_carlo", params=params or {})
        totals.append(res.metrics["total_cost"])
    import statistics
    return {
        "n_runs": n_runs,
        "mean": statistics.mean(totals),
        "stdev": statistics.stdev(totals) if len(totals) > 1 else 0,
        "min": min(totals),
        "max": max(totals),
        "totals": totals,
    }


def expanded_benchmark_configs(
    include_actual: bool = True,
) -> List[tuple]:
    """
    Реестр бенчмарков: (key, label, DemandConfig, mc_runs).
    Только описания — без результатов экспериментов.
    """
    items = [
        ("jump_up", "Скачок вверх 5→9", DemandConfig(preset="game_default"), 1),
        ("no_jump", "Постоянный 5", DemandConfig(preset="no_jump"), 1),
        ("jump_down", "Скачок вниз 9→5", DemandConfig(
            preset="jump_down", base=5.0, jump_week=5, jump_value=9.0,
        ), 1),
        ("ramp_up", "Плавный рост 5→9", DemandConfig(
            preset="ramp_up", base=5.0, jump_week=5, jump_value=9.0, ramp_weeks=6,
        ), 1),
        ("pulse", "Краткий всплеск 5→15", DemandConfig(
            preset="pulse", base=5.0, jump_value=15.0,
            pulse_weeks=[10, 11, 12, 13, 14],
        ), 1),
        ("double_shock", "Вверх, затем вниз", DemandConfig(
            preset="multi_jump", base=5.0,
            multi_jumps=[{"week": 5, "value": 12.0}, {"week": 28, "value": 5.0}],
        ), 1),
        ("no_initial_bump", "Старт 4, затем 9", DemandConfig(preset="no_initial_bump"), 1),
        ("stochastic", "Стохастический σ=2", DemandConfig(
            preset="stochastic", stochastic_mu=9.0, stochastic_sigma=2.0, seed=42,
        ), 25),
        ("volatile", "Высокая волатильность σ=4", DemandConfig(
            preset="volatile", base=5.0, stochastic_mu=9.0, stochastic_sigma=4.0, seed=7,
        ), 25),
        ("low_plateau", "Низкий плато 4", DemandConfig(preset="low_plateau", base=4.0), 1),
    ]
    if include_actual:
        items.append(("actual", "Факт Excel", DemandConfig(preset="actual"), 1))
    return items
