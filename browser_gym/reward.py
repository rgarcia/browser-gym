from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Protocol, Tuple


class Goal(Protocol):
    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]: ...


@dataclass
class UrlContainsGoal:
    substr: str
    success_reward: float = 1.0

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        if not trajectory:
            return 0.0, False
        url = trajectory[-1]["obs"].get("url", "")
        if self.substr in url:
            return self.success_reward, True
        return 0.0, False


@dataclass
class HtmlContainsGoal:
    substr: str
    success_reward: float = 1.0

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        if not trajectory:
            return 0.0, False
        snap = trajectory[-1]["obs"].get("snapshot", "")
        if self.substr in snap:
            return self.success_reward, True
        return 0.0, False


@dataclass
class StepAwareCompositeGoal:
    goals: List[Goal]
    shaping: float = 0.0  # e.g., -0.01

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        reward = 0.0
        success = False
        for g in self.goals:
            r, s = g.evaluate(trajectory)
            reward += float(r)
            success = success or s
        steps = len(trajectory) - 1  # exclude initial reset obs
        reward += self.shaping * max(0, steps)
        return reward, success


@dataclass
class UrlEqualsGoal:
    """
    Success when the page URL exactly equals the target URL (ignoring trailing slash).
    """

    url: str
    success_reward: float = 1.0

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        if not trajectory:
            return 0.0, False
        cur = trajectory[-1]["obs"].get("url", "")
        if cur.rstrip("/") == self.url.rstrip("/"):
            return self.success_reward, True
        return 0.0, False


@dataclass
class UrlInSetGoal:
    """
    Success when the page URL equals any of the provided URLs (ignoring trailing slash).
    """

    urls: List[str]
    success_reward: float = 1.0

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        if not trajectory:
            return 0.0, False
        cur = trajectory[-1]["obs"].get("url", "").rstrip("/")
        normalized = {u.rstrip("/") for u in self.urls}
        if cur in normalized:
            return self.success_reward, True
        return 0.0, False


@dataclass
class AllGoalsGoal:
    """
    Success only when ALL nested goals succeed. Returns success_reward once, otherwise 0.
    No shaping/partial credit.
    """

    goals: List[Goal]
    success_reward: float = 1.0

    def evaluate(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, bool]:
        if not trajectory:
            return 0.0, False
        for g in self.goals:
            _, s = g.evaluate(trajectory)
            if not s:
                return 0.0, False
        return self.success_reward, True


class LLMJudgeRewardWrapper:
    """
    Episodic/dense LLM-judged reward wrapper.
    Integrates with OpenRouter via OpenAI Python SDK (configure separately).
    """

    def __init__(self, *, judge_callable, dense: bool = False):
        self._judge = judge_callable
        self._dense = dense
        self._buffer: List[Dict[str, Any]] = []

    def on_reset(self):
        self._buffer = []

    def on_step(self, item: Dict[str, Any]) -> float:
        self._buffer.append(item)
        if not self._dense:
            return 0.0
        return float(self._judge(self._buffer))

    def on_episode_end(self) -> float:
        return float(self._judge(self._buffer))
