from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel


@dataclass
class EnvConfig:
    start_url: Optional[str]
    viewport: Tuple[int, int]
    timeout_sec: int
    max_steps: int
    snapshot_max_chars: int
    step_penalty: float
    success_reward: float
    kernel_options: Dict[str, Any]
    reuse_session_id: Optional[str]


#
# Action payload typing (validated via Pydantic in env.step)
#


class BaseAction(BaseModel):
    type: str


class PlaywrightAction(BaseAction):
    type: Literal["playwright"]
    code: str


class ClickAction(BaseAction):
    type: Literal["click"]
    x: int
    y: int
    button: Literal["left", "right", "middle"] = "left"
    click_type: Literal["down", "up", "click"] = "click"
    num_clicks: int = 1
    modifiers: List[str] = []


class MoveAction(BaseAction):
    type: Literal["move"]
    x: int
    y: int
    modifiers: List[str] = []


class TypeTextAction(BaseAction):
    type: Literal["type"]
    text: str
    delay_ms: int = 0


class KeysAction(BaseAction):
    type: Literal["keys"]
    keys: List[str]
    duration_ms: int = 0
    modifiers: List[str] = []


class ScrollAction(BaseAction):
    type: Literal["scroll"]
    x: int = 0
    y: int = 0
    delta_x: int = 0
    delta_y: int = 0


ActionPayload = Union[
    PlaywrightAction,
    ClickAction,
    MoveAction,
    TypeTextAction,
    KeysAction,
    ScrollAction,
]
