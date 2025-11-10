from __future__ import annotations

import copy
import json
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from ..kernel_client import KernelClient, KernelClientError
from ..reward import Goal
from ..types import (
    ClickAction,
    KeysAction,
    MoveAction,
    PlaywrightAction,
    ScrollAction,
    TypeTextAction,
)


class KernelBrowserEnv(gym.Env):
    """
    Gymnasium environment that controls a hosted Kernel browser.

    Observations:
        - snapshot (str): LLM-friendly text from Playwright `page._snapshotForAI()`, length-capped by `snapshot_max_chars`.
        - image (np.ndarray HxWx3 uint8): OS-level screenshot captured via Kernel Computer Controls,
          fixed-size based on `viewport` (resized if needed).
        - url (str): Current `page.url()`.

    Actions:
        JSON-encoded string describing one of:
            {"type":"playwright","code": string}
            {"type":"click","x":int,"y":int,"button?":"left|right|middle","click_type?":"click|down|up","num_clicks?":int,"modifiers?":[str]}
            {"type":"move","x":int,"y":int,"modifiers?":[str]}
            {"type":"type","text":str,"delay_ms?":int}
            {"type":"keys","keys":[str],"duration_ms?":int,"modifiers?":[str]}
            {"type":"scroll","x?":int,"y?":int,"delta_x?":int,"delta_y?":int}
        The action string is validated against internal Pydantic models before dispatch.

    Reward:
        By default, 0 each step. If a `goal` is provided, the environment maintains an internal
        trajectory and calls `goal.evaluate(trajectory)` on each step:
            - Adds the returned delta to reward
            - If success=True, adds `success_reward` and sets terminated=True
        A per-step shaping penalty can be applied via `step_penalty` (negative values typical).

    Rendering:
        metadata["render_modes"] = ["human", "rgb_array"].
        - render_mode="rgb_array": `render()` returns the latest screenshot as an RGB array.
        - render_mode="human": currently a no-op (placeholder for future live view hooks).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 2}

    def __init__(
        self,
        *,
        start_url: Optional[str] = None,
        viewport: Tuple[int, int] = (1024, 768),
        timeout_sec: int = 60,
        max_steps: int = 50,
        snapshot_max_chars: int = 200_000,
        action_history_length: int = 0,
        action_history_max_chars: int = 20_000,
        secrets_map: Optional[Dict[str, str]] = None,
        step_penalty: float = 0.0,
        success_reward: float = 1.0,
        kernel_options: Optional[Dict[str, Any]] = None,
        goal: Optional[Goal] = None,
        reuse_session_id: Optional[str] = None,
        render_mode: Optional[str] = None,
        kernel_client: Optional[KernelClient] = None,
    ):
        """
        Args:
            start_url: Optional URL to navigate to on reset(). If provided and a new browser
                is created, the env runs `page.goto(start_url)` before returning the first observation.
            viewport: (width, height) in pixels used to set/assume screenshot size. Screenshots are
                resized to this viewport to keep the observation image shape stable.
            timeout_sec: Timeout for Kernel Playwright execution calls (e.g., code snippets, maintenance).
            max_steps: Maximum number of environment steps before the episode is truncated=True.
            snapshot_max_chars: Maximum number of characters to keep from `page._snapshotForAI()` in the observation.
            action_history_length: Number of most recent executed actions to include in the observation (0 disables).
            action_history_max_chars: Maximum characters for the serialized recent actions string placed in observation.
            secrets_map: Optional mapping of placeholder -> sensitive_value.
                - On dispatch, placeholders in action payload strings are replaced with their sensitive values.
                - In observations (recent_actions), sensitive values are redacted back to their placeholders.
                This attribute is mutable; you can update `env.secrets_map` after construction.
            step_penalty: Per-step additive reward (typically non-positive) applied every step.
            success_reward: Additional reward added when `goal.evaluate(...)` returns success=True; episode
                is terminated in that case.
            kernel_options: Extra keyword arguments forwarded to `Kernel.browsers.create(...)`, for example:
                `{"headless": True, "persistence": {"id": "my-session"}, ...}`.
            goal: Optional goal object implementing `evaluate(trajectory) -> (delta: float, success: bool)`.
                The env appends to an internal trajectory and queries the goal each step to shape reward and termination.
            reuse_session_id: If provided, the env connects to an existing Kernel browser session instead of creating
                a new one. On reset, it enforces a single tab and attempts to open `chrome://newtab`.
            render_mode: Standard Gymnasium render mode. Supported values:
                - "rgb_array": `render()` returns the latest screenshot as an RGB array
                - "human": no-op placeholder; useful to signal intent for human viewing
                - None: rendering disabled (fastest)
            kernel_client: Optional injected KernelClient for custom transport/testing. If not provided, a default
                client is constructed using environment variables (e.g., KERNEL_API_KEY).
        """
        super().__init__()
        self.render_mode = render_mode
        self.start_url = start_url
        self.viewport = viewport
        self.timeout_sec = timeout_sec
        self.max_steps = max_steps
        self.snapshot_max_chars = snapshot_max_chars
        self.action_history_length = max(0, int(action_history_length))
        self.action_history_max_chars = max(1000, int(action_history_max_chars))
        # Mutable map: placeholder -> sensitive value
        self.secrets_map: Dict[str, str] = dict(secrets_map or {})
        self.step_penalty = step_penalty
        self.success_reward = success_reward
        self.kernel_options = kernel_options or {}
        self.goal = goal
        self.reuse_session_id = reuse_session_id
        self._steps = 0
        self._session_id: Optional[str] = None
        self._last_rgb: Optional[np.ndarray] = None
        self._trajectory: List[Dict[str, Any]] = []
        self._kernel = kernel_client or KernelClient()

        h, w = self.viewport[1], self.viewport[0]
        self.observation_space = spaces.Dict(
            {
                "snapshot": spaces.Text(max_length=self.snapshot_max_chars),
                "image": spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
                "url": spaces.Text(max_length=2048),
                # JSON-serialized list of recent actions (most recent first); empty string if disabled.
                "recent_actions": spaces.Text(max_length=self.action_history_max_chars),
            }
        )
        self.action_space = spaces.Text(max_length=16384)

    # ---- Gym API ----
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        self._steps = 0
        self._trajectory = []

        info: Dict[str, Any] = {}
        try:
            if self.reuse_session_id:
                self._session_id = self.reuse_session_id
                self._ensure_single_newtab()
            else:
                self._session_id = self._kernel.create_browser(
                    viewport=self.viewport, **self.kernel_options
                )
                if self.start_url:
                    self._navigate(self.start_url)

            obs = self._build_observation()
            self._append_trajectory(None, obs, info)
            return obs, info
        except KernelClientError as e:
            info["kernel_error"] = str(e)
            # Return blank observation in error case within the defined space
            h, w = self.viewport[1], self.viewport[0]
            blank = np.zeros((h, w, 3), dtype=np.uint8)
            obs = {"snapshot": "", "image": blank, "url": ""}
            self._last_rgb = blank
            return obs, info

    def step(
        self, action: str
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        assert self._session_id is not None, "Environment not reset"
        self._steps += 1
        info: Dict[str, Any] = {}
        # Base reward shaping (negative values penalize each step)
        reward = float(self.step_penalty) if self.step_penalty else 0.0
        terminated = False
        truncated = False

        # Dispatch action (JSON-encoded)
        try:
            raw = json.loads(action)
        except Exception as e:
            info["action_error"] = f"Invalid JSON: {e}"
            raw = {"type": "noop"}

        # Validate action using Pydantic models
        payload: Dict[str, Any]
        try:
            atype = str(raw.get("type", "noop"))
            model: Optional[type] = None
            if atype == "playwright":
                model = PlaywrightAction
            elif atype == "click":
                model = ClickAction
            elif atype == "move":
                model = MoveAction
            elif atype == "type":
                model = TypeTextAction
            elif atype == "keys":
                model = KeysAction
            elif atype == "scroll":
                model = ScrollAction

            if model is not None:
                payload = model(**raw).model_dump()
            else:
                payload = {"type": "noop"}
        except Exception as e:
            info["validation_error"] = f"Invalid action schema: {e}"
            payload = {"type": "noop"}

        try:
            # Substitute placeholders with secrets at dispatch time
            payload_to_dispatch = self._apply_secrets_to_payload(payload)
            self._dispatch_action(payload_to_dispatch)
            obs = self._build_observation()
        except KernelClientError as e:
            info["kernel_error"] = str(e)
            obs = self._last_obs_fallback()

        # Reward and termination via goal on full trajectory
        if self.goal is not None:
            self._append_trajectory(payload, obs, info)
            delta, success = self.goal.evaluate(self._trajectory)
            delta_f = float(delta)
            reward += delta_f
            if success:
                # Add terminal success reward only if goal didn't already provide one
                if delta_f == 0.0:
                    reward += float(self.success_reward)
                terminated = True

        if self._steps >= self.max_steps:
            truncated = True

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._last_rgb
        return None

    def close(self):
        if self._session_id and not self.reuse_session_id:
            try:
                self._kernel.delete_browser(self._session_id)
            except Exception:
                pass
        self._session_id = None

    # ---- Internals ----
    def _dispatch_action(self, payload: Dict[str, Any]) -> None:
        t = payload.get("type", "noop")
        sid = self._session_id
        if sid is None:
            raise KernelClientError("Missing session id")

        if t == "playwright":
            code: str = payload.get("code", "")
            if not code:
                return
            self._kernel.execute_playwright(
                sid, code=code, timeout_sec=self.timeout_sec
            )
        elif t == "click":
            self._kernel.click(
                sid,
                x=int(payload["x"]),
                y=int(payload["y"]),
                button=str(payload.get("button", "left")),
                click_type=str(payload.get("click_type", "click")),
                num_clicks=int(payload.get("num_clicks", 1)),
                modifiers=list(payload.get("modifiers", [])),
            )
        elif t == "move":
            self._kernel.move(
                sid,
                x=int(payload["x"]),
                y=int(payload["y"]),
                modifiers=list(payload.get("modifiers", [])),
            )
        elif t == "type":
            self._kernel.type_text(
                sid,
                text=str(payload.get("text", "")),
                delay_ms=int(payload.get("delay_ms", 0)),
            )
        elif t == "keys":
            self._kernel.press_keys(
                sid,
                keys=list(payload.get("keys", [])),
                duration_ms=int(payload.get("duration_ms", 0)),
                modifiers=list(payload.get("modifiers", [])),
            )
        elif t == "scroll":
            self._kernel.scroll(
                sid,
                x=int(payload.get("x", 0)),
                y=int(payload.get("y", 0)),
                delta_x=int(payload.get("delta_x", 0)),
                delta_y=int(payload.get("delta_y", 0)),
            )
        elif t == "noop":
            return
        else:
            raise KernelClientError(f"Unsupported action type: {t}")

    def _snapshot_and_url(self) -> Tuple[str, str]:
        assert self._session_id is not None
        # Playwright snapshot + url
        code = """
          const snapshot = await page._snapshotForAI();
          const url = page.url();
          return { snapshot, url };
        """
        result = self._kernel.execute_playwright(
            self._session_id, code=code, timeout_sec=self.timeout_sec
        )
        snapshot = str(result.get("snapshot", ""))[: self.snapshot_max_chars]
        url = str(result.get("url", ""))
        return snapshot, url

    def _screenshot_rgb(self) -> np.ndarray:
        assert self._session_id is not None
        blob = self._kernel.screenshot(self._session_id, region=None)
        image = Image.open(BytesIO(blob)).convert("RGB")
        # Ensure fixed size via viewport
        if image.size != self.viewport:
            image = image.resize(self.viewport, Image.BILINEAR)
        arr = np.array(image, dtype=np.uint8)
        # PIL gives (W,H); numpy is (H,W,3)
        self._last_rgb = arr
        return arr

    def _build_observation(self) -> Dict[str, Any]:
        snapshot, url = self._snapshot_and_url()
        # Redact secrets from snapshot text before exposing to the agent/LLM
        if snapshot:
            snapshot = self._redact_string(snapshot)
        rgb = self._screenshot_rgb()
        obs = {
            "snapshot": snapshot,
            "image": rgb,
            "url": url,
            "recent_actions": self._recent_actions_json(),
        }
        self._last_rgb = rgb
        return obs

    def _last_obs_fallback(self) -> Dict[str, Any]:
        h, w = self.viewport[1], self.viewport[0]
        if self._last_rgb is None:
            self._last_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        return {"snapshot": "", "image": self._last_rgb, "url": ""}

    def _navigate(self, url: str) -> None:
        assert self._session_id is not None
        code = f"""
          await page.goto({json.dumps(url)});
          return true;
        """
        self._kernel.execute_playwright(
            self._session_id, code=code, timeout_sec=self.timeout_sec
        )

    def _ensure_single_newtab(self) -> None:
        assert self._session_id is not None
        # Set viewport
        code_viewport = f"""
          await page.setViewportSize({{"width": {self.viewport[0]}, "height": {self.viewport[1]}}});
          return true;
        """
        self._kernel.execute_playwright(
            self._session_id, code=code_viewport, timeout_sec=self.timeout_sec
        )

        # Close extra pages and ensure chrome://newtab
        code_tabs = """
          const pages = context.pages();
          for (const p of pages) {
            if (p !== page) { try { await p.close(); } catch (e) {} }
          }
          if (page.url() !== 'chrome://newtab/' && page.url() !== 'chrome://newtab') {
            try { await page.goto('chrome://newtab'); } catch (e) {}
          }
          return { pages: pages.length, current: page.url() };
        """
        self._kernel.execute_playwright(
            self._session_id, code=code_tabs, timeout_sec=self.timeout_sec
        )

    def _append_trajectory(
        self,
        action: Optional[Dict[str, Any]],
        obs: Dict[str, Any],
        info: Dict[str, Any],
    ) -> None:
        self._trajectory.append(
            {
                "step": self._steps,
                "action": action,
                "obs": {
                    "url": obs.get("url", ""),
                    "snapshot": obs.get("snapshot", "")[:2048],
                },
                "info": dict(info),
            }
        )

    def _recent_actions_json(self) -> str:
        """
        Returns a JSON string of the most recent executed actions (most recent first),
        limited to `action_history_length`. If disabled, returns an empty string.
        """
        if self.action_history_length <= 0:
            return ""
        # Collect actions that are not None from the trajectory
        acts: List[Dict[str, Any]] = []
        for item in reversed(self._trajectory):
            act = item.get("action")
            if act is None:
                continue
            acts.append(self._redact_action_payload(act))
            if len(acts) >= self.action_history_length:
                break
        try:
            s = json.dumps(acts, ensure_ascii=False)
        except Exception:
            s = "[]"
        if len(s) > self.action_history_max_chars:
            s = s[: self.action_history_max_chars]
        return s

    def _redact_action_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep copy and redact sensitive strings in action payload, replacing
        sensitive_value -> placeholder (inverse of `secrets_map`).
        """
        if not self.secrets_map:
            return copy.deepcopy(payload)

        def redact_obj(obj: Any) -> Any:
            if isinstance(obj, str):
                out = obj
                for placeholder, secret in self.secrets_map.items():
                    if not secret:
                        continue
                    try:
                        out = out.replace(secret, placeholder)
                    except Exception:
                        pass
                return out
            if isinstance(obj, list):
                return [redact_obj(x) for x in obj]
            if isinstance(obj, dict):
                return {k: redact_obj(v) for k, v in obj.items()}
            return obj

        return redact_obj(payload)

    def _apply_secrets_to_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deep copy and replace placeholders with secrets according to `secrets_map`
        (placeholder -> sensitive_value) before dispatching to browser.
        """
        if not self.secrets_map:
            return copy.deepcopy(payload)

        def sub_obj(obj: Any) -> Any:
            if isinstance(obj, str):
                out = obj
                for placeholder, secret in self.secrets_map.items():
                    if not placeholder:
                        continue
                    try:
                        out = out.replace(placeholder, secret)
                    except Exception:
                        pass
                return out
            if isinstance(obj, list):
                return [sub_obj(x) for x in obj]
            if isinstance(obj, dict):
                return {k: sub_obj(v) for k, v in obj.items()}
            return obj

        return sub_obj(payload)

    def _redact_string(self, text: str) -> str:
        """
        Replace any sensitive values present in `text` with their placeholder tokens
        using the inverse of `secrets_map` (secret -> placeholder).
        """
        if not self.secrets_map or not text:
            return text
        redacted = text
        for placeholder, secret in self.secrets_map.items():
            if not secret:
                continue
            try:
                redacted = redacted.replace(secret, placeholder)
            except Exception:
                pass
        return redacted
