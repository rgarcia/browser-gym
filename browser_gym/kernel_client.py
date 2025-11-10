from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from kernel import Kernel


class KernelClientError(RuntimeError):
    pass


class KernelClient:
    """
    Thin wrapper around the Kernel Python SDK for Browser operations.
    """

    def __init__(
        self,
        *,
        api_key_env: str = "KERNEL_API_KEY",
        base_url_env: str = "KERNEL_BASE_URL",
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise KernelClientError(f"Missing {api_key_env} environment variable")
        base_url = os.getenv(base_url_env, None)
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        if timeout is not None:
            client_kwargs["timeout"] = timeout
        if max_retries is not None:
            client_kwargs["max_retries"] = max_retries
        self._client = Kernel(**client_kwargs)

    # ---- Browsers ----
    def create_browser(
        self,
        *,
        viewport: Optional[Tuple[int, int]] = None,
        timeout_seconds: int = 60 * 60,
        **kwargs,
    ) -> str:
        payload: Dict[str, Any] = dict(kwargs or {})
        if viewport is not None:
            payload["viewport"] = {"width": viewport[0], "height": viewport[1]}
        payload["timeout_seconds"] = timeout_seconds
        browser = self._client.browsers.create(**payload)
        return str(browser.session_id)

    def delete_browser(self, session_id: str) -> None:
        self._client.browsers.delete_by_id(session_id)

    # ---- Playwright ----
    def execute_playwright(
        self, session_id: str, *, code: str, timeout_sec: int
    ) -> Dict[str, Any]:
        resp = self._client.browsers.playwright.execute(
            id=session_id, code=code, timeout_sec=timeout_sec
        )
        if not resp.success:
            raise KernelClientError(resp.error or "Playwright execution failed")
        result = resp.result
        if isinstance(result, dict):
            return result
        return {
            "result": result,
            "stdout": resp.stdout,
            "stderr": resp.stderr,
            "success": resp.success,
        }

    # ---- Computer Controls ----
    def screenshot(self, session_id: str, *, region: Optional[Dict[str, int]]) -> bytes:
        if region:
            resp = self._client.browsers.computer.capture_screenshot(
                id=session_id,
                region={
                    "x": region.get("x", 0),
                    "y": region.get("y", 0),
                    "width": region.get("width", 0),
                    "height": region.get("height", 0),
                },
            )
        else:
            resp = self._client.browsers.computer.capture_screenshot(id=session_id)
        return resp.read()

    def click(
        self,
        session_id: str,
        *,
        x: int,
        y: int,
        button: str = "left",
        click_type: str = "click",
        num_clicks: int = 1,
        modifiers: Optional[List[str]] = None,
    ) -> None:
        self._client.browsers.computer.click_mouse(
            id=session_id,
            x=x,
            y=y,
            button=button,
            click_type=click_type,
            num_clicks=num_clicks,
            hold_keys=modifiers or [],
        )

    def move(
        self, session_id: str, *, x: int, y: int, modifiers: Optional[List[str]] = None
    ) -> None:
        self._client.browsers.computer.move_mouse(
            id=session_id, x=x, y=y, hold_keys=modifiers or []
        )

    def type_text(self, session_id: str, *, text: str, delay_ms: int = 0) -> None:
        self._client.browsers.computer.type_text(
            id=session_id, text=text, delay=delay_ms
        )

    def press_keys(
        self,
        session_id: str,
        *,
        keys: List[str],
        duration_ms: int = 0,
        modifiers: Optional[List[str]] = None,
    ) -> None:
        self._client.browsers.computer.press_key(
            id=session_id, keys=keys, duration=duration_ms, hold_keys=modifiers or []
        )

    def scroll(
        self, session_id: str, *, x: int, y: int, delta_x: int, delta_y: int
    ) -> None:
        self._client.browsers.computer.scroll(
            id=session_id, x=x, y=y, delta_x=delta_x, delta_y=delta_y
        )
