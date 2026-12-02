"""
rl_policy.py
------------
Reinforcement Learning (RL) Policy Manager for ScholarFlow.
Implements an epsilon-greedy multi-armed bandit over discrete response
strategies and persists user reward scores and qualitative feedback to JSON.
"""

import json
import os
import random
from typing import Dict, List, Tuple


class RLPolicyManager:
    """Manages strategy selection and reward-based policy improvement across sessions."""

    def __init__(self, filepath: str = "rewards.json"):
        self.filepath = filepath
        self.strategies: Dict[str, str] = {
            "concise_bullets": (
                "Present findings as concise, scannable bullet points with inline citations."
            ),
            "deep_comparative": (
                "Write a detailed comparative analysis contrasting perspectives across sources."
            ),
            "structured_brief": (
                "Organize into Executive Summary, Key Themes, Cross-Source Connections, "
                "and Open Questions."
            ),
        }
        self.data = self._load()

    def _load(self) -> Dict:
        """Load persisted reward history from disk or initialize empty state."""
        if os.path.exists(self.filepath):
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"scores": {k: [] for k in self.strategies}, "notes": []}

    def save(self) -> None:
        """Persist reward scores and feedback notes to JSON."""
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def select_strategy(self, epsilon: float = 0.2) -> Tuple[str, str]:
        """
        Select a response strategy using an epsilon-greedy policy:
        - With probability `epsilon` (or if no data exists), explore a random strategy.
        - Otherwise, exploit the strategy with the highest average user reward.
        """
        all_empty = all(len(v) == 0 for v in self.data["scores"].values())

        if random.random() < epsilon or all_empty:
            name = random.choice(list(self.strategies.keys()))
        else:
            averages = {
                k: (sum(v) / len(v) if v else 0.0)
                for k, v in self.data["scores"].items()
            }
            name = max(averages, key=averages.get)

        instruction = self.strategies[name]
        recent_notes: List[str] = self.data.get("notes", [])[-3:]
        if recent_notes:
            instruction += f" User preferences from past feedback: {'; '.join(recent_notes)}"

        return name, instruction

    def record_reward(self, strategy_name: str, rating: int, note: str = "") -> None:
        """Record a numerical reward (1-5) and optional feedback note."""
        if strategy_name not in self.data["scores"]:
            self.data["scores"][strategy_name] = []
        clamped = max(1, min(5, int(rating)))
        self.data["scores"][strategy_name].append(clamped)
        if note and note.strip():
            self.data["notes"].append(note.strip())
        self.save()
