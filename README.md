# browser-gym

[Gymnasium](https://gymnasium.farama.org/) environment for training browser agents on [Kernel](https://www.onkernel.com/) hosted browsers.

## Install

- Python 3.11+

```bash
uv sync
```

## Auth

- Set `KERNEL_API_KEY` in your environment.
- For examples, set `OPENROUTER_API_KEY` to use OpenRouter (OpenAI SDK-compatible).

## Usage

```python
import json
from browser_gym import KernelBrowserEnv

env = KernelBrowserEnv(start_url="https://example.com", viewport=(1024, 768))
obs, info = env.reset()

# Example: Playwright action
code = "await page.goto('https://example.com'); return true;"
obs, reward, terminated, truncated, info = env.step(json.dumps({"type": "playwright", "code": code}))
```

## Observations

- `snapshot`: text from `page._snapshotForAI()` (LLM-friendly)
- `image`: OS-level screenshot via Kernel Computer Controls (fixed size by viewport)
- `url`: current page URL

## Actions

Single JSON-encoded string in a `gym.spaces.Text`:

- Playwright: `{ "type": "playwright", "code": string }`
- Click: `{ "type": "click", "x": int, "y": int, "button": "left|right|middle" }`
- Move: `{ "type": "move", "x": int, "y": int }`
- Type: `{ "type": "type", "text": string }`
- Keys: `{ "type": "keys", "keys": [ "Ctrl+t" ] }`
- Scroll: `{ "type": "scroll", "x": int, "y": int, "delta_x": int, "delta_y": int }`

## Examples

- Vision + tools (Qwen-VL via OpenRouter): `examples/vision_tools_llm.py`
- Text → Playwright (Qwen via OpenRouter): `examples/text_playwright_llm.py`

### Running the examples with uv

Requires `uv` and a `.env` file containing `KERNEL_API_KEY` and `OPENROUTER_API_KEY`.

From the project root:

```bash
# Text → Playwright example
PYTHONPATH=. uv run --env-file .env python examples/text_playwright_llm.py
```

```bash
# Vision + tools example
PYTHONPATH=. uv run --env-file .env python examples/vision_tools_llm_advanced.py
```

## Testing

Live tests require `KERNEL_API_KEY`:

```bash
pytest -q
```

## Docs

- Kernel Playwright execution: https://www.onkernel.com/docs/browsers/playwright-execution
- Kernel Computer Controls (screenshots): https://www.onkernel.com/docs/browsers/computer-controls#take-screenshots
