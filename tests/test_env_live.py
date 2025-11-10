import json
import os

import pytest
from gymnasium.utils.env_checker import check_env

from browser_gym import KernelBrowserEnv

pytestmark = pytest.mark.skipif(
    not os.getenv("KERNEL_API_KEY"),
    reason="Requires KERNEL_API_KEY to run live Kernel tests",
)


def test_reset_and_spaces():
    env = KernelBrowserEnv(
        start_url="https://example.com", viewport=(640, 480), max_steps=2
    )
    obs, info = env.reset()
    check_env(env, warn=True)
    assert "snapshot" in obs and "image" in obs and "url" in obs
    assert obs["image"].shape == (480, 640, 3)
    env.close()


def test_noop_and_click():
    env = KernelBrowserEnv(
        start_url="https://example.com", viewport=(640, 480), max_steps=2
    )
    obs, info = env.reset()

    # No-op
    obs, reward, terminated, truncated, info = env.step(json.dumps({"type": "noop"}))
    assert not terminated

    # Click somewhere near top-left (should be safe)
    obs, reward, terminated, truncated, info = env.step(
        json.dumps({"type": "click", "x": 50, "y": 50})
    )
    assert "image" in obs
    env.close()
