import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from openai import OpenAI
from PIL import Image

from browser_gym import KernelBrowserEnv
from browser_gym.reward import AllGoalsGoal, HtmlContainsGoal, UrlInSetGoal
from browser_gym.types import PlaywrightAction

PLAYWRIGHT_GUIDANCE = """
Execute a focused Playwright action against the current page.
This tool works best for ATOMIC OPERATIONS - one action per call.
Examples of good uses: navigate to URL, click element, extract text, check visibility, fill form field, take screenshot.
Do NOT combine multiple actions in one call (e.g., navigate + click in same code).
If you need to do multiple things, make separate tool calls.
IMPORTANT: Always use short timeouts (5000ms or less) for selector methods to fail fast.
Add { timeout: 5000 } to methods like click(), fill(), isVisible(), etc.
Examples: .click({ timeout: 5000 }), .isVisible({ timeout: 3000 })
If a selector times out, try a different selector strategy instead of retrying.
Expected to receive a 'page' variable (Playwright Page object).
Always include a return statement with the result.
The return value appears in the 'result' field of the response.
"""

PLACEHOLDER_POLICY = """
Placeholder policy for sensitive values:
- When you need to type credentials or other sensitive values, you MUST use placeholder tokens
  instead of literal values. Use the exact tokens: USERNAME and PASSWORD.
- Do not reveal or echo the actual sensitive values. Only include these placeholders in your code.
Examples:
- await page.fill('input[name="acct"]', 'USERNAME');
- await page.fill('input[name="pw"]', 'PASSWORD');
The system will substitute these placeholders at execution time.

Also keep in mind that when you see snapshot text, these placeholders will appear in place of their actual values.
"""


def main():
    parser = argparse.ArgumentParser(
        description="Advanced text Playwright example with placeholders and HN login goal."
    )
    parser.add_argument("--username", required=True, help="Username credential")
    parser.add_argument("--password", required=True, help="Password credential")
    parser.add_argument(
        "--model", default="qwen/qwen3-vl-8b-instruct", help="Model name"
    )
    parser.add_argument(
        "--max-steps", type=int, default=12, help="Maximum number of environment steps"
    )
    parser.add_argument("--viewport-w", type=int, default=1920)
    parser.add_argument("--viewport-h", type=int, default=1080)
    parser.add_argument(
        "--action-history-length",
        type=int,
        default=5,
        help="Number of previous actions to include in observation and prompt",
    )
    args = parser.parse_args()

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY")
    )
    model = args.model

    env: KernelBrowserEnv = KernelBrowserEnv(
        start_url="https://news.ycombinator.com",
        viewport=(args.viewport_w, args.viewport_h),
        max_steps=args.max_steps,
        action_history_length=max(0, int(args.action_history_length)),
        # Env handles substituting placeholders -> secrets at dispatch,
        # and redacting secrets back to placeholders in observations/history.
        secrets_map={
            "USERNAME": args.username,
            "PASSWORD": args.password,
        },
        goal=AllGoalsGoal(
            goals=[
                UrlInSetGoal(
                    urls=[
                        "https://news.ycombinator.com",
                        "https://news.ycombinator.com/news",
                    ]
                ),
                HtmlContainsGoal(args.username),
            ],
            success_reward=1.0,
        ),
        step_penalty=-0.1,
    )
    obs, info = env.reset()

    objective = (
        "Log in using the provided credentials. Use placeholders only in your code: "
        "USERNAME for the username and PASSWORD for the password."
    )

    # Output directory for screenshots
    out_dir = Path(".tmp") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    total_reward = 0.0
    trajectory = []

    tools = [
        {
            "type": "function",
            "function": {
                "name": "propose_playwright_code",
                "description": (PLAYWRIGHT_GUIDANCE),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "TypeScript using `page`",
                        },
                    },
                    "required": ["code"],
                },
            },
        }
    ]

    for step_idx in range(1, args.max_steps + 1):
        # Prepare prompt with snapshot and optional recent actions history
        recent_actions_json = str(obs.get("recent_actions", "") or "")
        recent_block = ""
        if recent_actions_json:
            recent_block = (
                f"\nRecent actions (most recent first):\n{recent_actions_json[:3000]}"
            )

        snapshot_text = obs.get("snapshot", "") or ""
        prompt = (
            f"{PLACEHOLDER_POLICY}\n"
            f"{recent_block}\n"
            f"Objective: {objective}\n"
            f"Snapshot:\n{snapshot_text[:4000]}"
        )

        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )

        code = ""
        choice = completion.choices[0]
        if choice.message.tool_calls:
            tc = choice.message.tool_calls[0]
            if tc.function.name == "propose_playwright_code":
                try:
                    args_json = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args_json = {}
                code = args_json.get("code", "") or ""
        else:
            # Fallback to message content (rare)
            code = (choice.message.content or "").strip()

        print(f"\n[step {step_idx}] Proposed Playwright code:")
        snippet = (code or "").strip()
        if len(snippet) > 400:
            snippet = snippet[:400] + " ... <truncated>"
        print(snippet or "<empty>")

        # Save pre-action screenshot
        try:
            im_before = Image.fromarray(obs["image"].astype(np.uint8))
            im_before.save(out_dir / f"step-{step_idx - 1}-obs.png")
        except Exception:
            pass

        # Step the environment with proposed code (placeholders preserved; env substitutes secrets)
        action_payload = PlaywrightAction(type="playwright", code=code)
        obs, reward_env, terminated, truncated, info = env.step(
            action_payload.model_dump_json()
        )
        total_reward += float(reward_env or 0.0)

        current_url = obs.get("url", "")
        print(
            f"[step {step_idx}] reward={reward_env:.3f}  terminated={terminated}  truncated={truncated}  url={current_url}"
        )
        snapshot_text = obs.get("snapshot", "") or ""
        snap_len = len(snapshot_text)
        snap_preview = (
            snapshot_text[:200] + ("..." if snap_len > 200 else "")
        ).replace("\n", " ")
        print(
            f'[step {step_idx}] obs.url={current_url}  snapshot_len={snap_len}  snapshot_preview="{snap_preview}"'
        )

        if terminated:
            try:
                im_final = Image.fromarray(obs["image"].astype(np.uint8))
                im_final.save(out_dir / "step-terminated.png")
            except Exception:
                pass

        trajectory.append(
            {
                "step": step_idx,
                "reward": float(reward_env or 0.0),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "url": current_url,
                "action_code": snippet,
            }
        )

        if terminated or truncated:
            break

    env.close()

    print("\n=== Episode Summary (text playwright advanced) ===")
    print(f"total_reward={total_reward:.3f}  steps={len(trajectory)}")
    if trajectory:
        print(f"final_url={trajectory[-1]['url']}")
    for t in trajectory:
        print(
            f"- step {t['step']}: reward={t['reward']:.3f}, term={t['terminated']}, trunc={t['truncated']}, url={t['url']}"
        )


if __name__ == "__main__":
    main()
