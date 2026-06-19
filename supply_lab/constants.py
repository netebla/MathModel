"""Константы из ноутбука анализ_цепи_поставок.ipynb."""

PHASES = [
    (1, 10, "Стабильность", "#e8f5e9"),
    (11, 23, "Дефицит", "#ffebee"),
    (24, 52, "Затоваривание", "#e3f2fd"),
]

PHASE_DEFS = [(1, 10, "Стабильность"), (11, 23, "Дефицит"), (24, 52, "Затоваривание")]

ECHELONS = [
    ("demand", "Спрос", "#333"),
    ("retail", "Ритейл", "#1f77b4"),
    ("wholesaler", "Оптовик", "#ff7f0e"),
    ("distributor", "Дистрибьютор", "#2ca02c"),
    ("factory", "Завод", "#d62728"),
]

INCOMING_KEY = {
    "retail": "demand",
    "wholesaler": "retail",
    "distributor": "wholesaler",
    "factory": "distributor",
}

INFO_DELAYS = [0, 1, 2, 3, 4]
MA_WINDOWS_EX = [2, 3, 4]

FEATURE_RU = {
    "incoming": "входящий",
    "backlog": "дефицит",
    "inventory": "запас",
    "ma2_incoming": "MA₂(вх)",
    "ma3_incoming": "MA₃(вх)",
    "ma4_incoming": "MA₄(вх)",
    "ma2_backlog": "MA₂(деф)",
    "ma3_backlog": "MA₃(деф)",
    "ma4_backlog": "MA₄(деф)",
    "spike": "всплеск",
    "net_need": "net_need",
    "max_in_ma3": "max(вх, MA₃)",
    "visible_demand": "спрос",
    "const": "c",
}

FORMULA_FEATURES = {
    "F1: входящий + k·дефицит": ["incoming", "backlog"],
    "F2: α·вх + β·деф + c": ["incoming", "backlog", "const"],
    "F3: + γ·запас": ["incoming", "backlog", "inventory", "const"],
    "F4: + δ·MA₃(вх)": ["incoming", "backlog", "ma3_incoming", "const"],
    "F5: + ε·спрос(d)": ["incoming", "backlog", "visible_demand", "const"],
    "F6: MA₃ + спрос(d)": ["incoming", "backlog", "ma3_incoming", "visible_demand", "const"],
}

ECHELON_FORMULAS = {
    "retail": [
        "F1: входящий + k·дефицит",
        "F2: α·вх + β·деф + c",
        "F3: + γ·запас",
        "F4: + δ·MA₃(вх)",
    ],
    "wholesaler": list(FORMULA_FEATURES),
    "distributor": list(FORMULA_FEATURES),
    "factory": list(FORMULA_FEATURES),
}

FEATURE_LABELS = {
    "incoming": "α(вх)",
    "backlog": "β(деф)",
    "inventory": "γ(зап)",
    "ma3_incoming": "δ(MA₃)",
    "visible_demand": "ε(спрос)",
    "const": "c",
    "k": "k",
}

MODEL_COLS = ["incoming", "backlog", "ma3_incoming", "const"]
COL_LABELS = ["α(вх)", "β(деф)", "δ(MA₃)", "γ"]
SEG_MODEL_COLS = MODEL_COLS
SEG_LABELS = COL_LABELS

POLICY_TYPES = [
    "pass_through",
    "deficit_k",
    "moving_avg",
    "shared_demand",
    "info_delay",
    "fitted_84",
    "fitted_9",
    "fitted_10",
    "phase_fixed",
    "phase_adaptive",
    "custom_linear",
    "replay_actual",
]
