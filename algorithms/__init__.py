from .monte_carlo import MonteCarloAgent
from .q_learning import QLearningAgent
from .sarsa import SarsaAgent

TABULAR_AGENTS = {"monte_carlo": MonteCarloAgent, "sarsa": SarsaAgent, "q_learning": QLearningAgent}


def load_tabular(path):
    """Load any saved tabular agent; the class is chosen from the sidecar JSON."""
    import json
    from pathlib import Path

    with open(Path(path).with_suffix(".json"), encoding="utf-8") as fh:
        algo = json.load(fh)["algo"]
    return TABULAR_AGENTS[algo].load(path)
