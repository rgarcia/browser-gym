import json
import os

from openai import OpenAI

from browser_gym import KernelBrowserEnv
from browser_gym.reward import UrlContainsGoal
from browser_gym.types import PlaywrightAction

PLAYWRIGHT_GUIDANCE = """
You will receive a snapshot text of the current page and an objective.
Return a short Playwright TypeScript snippet using the provided `page` object to move toward the objective.
Do not include imports or function wrappers; return only code lines.
"""


def main():
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY")
    )
    model = "qwen/qwen3-vl-8b-instruct"

    env: KernelBrowserEnv = KernelBrowserEnv(
        start_url="https://example.com",
        max_steps=5,
        goal=UrlContainsGoal("https://www.iana.org/help/example-domains"),
        step_penalty=-0.1,
    )
    obs, info = env.reset()

    objective = "Click the first link on the page and report the new URL."

    total_reward = 0.0
    trajectory = []

    for step_idx in range(1, 6):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "propose_playwright_code",
                    "description": (
                        "Return a minimal Playwright TypeScript snippet using `page` to progress the objective. "
                        "Prefer returning values using `return ...` instead of console.log. "
                        "All page.click actions should include a timeout of 5 seconds, e.g., "
                        "`await page.click(selector, { timeout: 5000 });`."
                    ),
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

        prompt = f"{PLAYWRIGHT_GUIDANCE}\nObjective: {objective}\nSnapshot:\n{obs['snapshot'][:4000]}"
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
                args = json.loads(tc.function.arguments or "{}")
                code = args.get("code", "") or ""
        else:
            code = choice.message.content or ""

        print(f"\n[step {step_idx}] Proposed Playwright code:")
        snippet = (code or "").strip()
        if len(snippet) > 400:
            snippet = snippet[:400] + " ... <truncated>"
        print(snippet or "<empty>")

        # Build typed action and send JSON to env.step
        action_payload = PlaywrightAction(type="playwright", code=code)
        obs, reward_env, terminated, truncated, info = env.step(
            action_payload.model_dump_json()
        )
        total_reward += float(reward_env or 0.0)

        current_url = obs.get("url", "")
        print(
            f"[step {step_idx}] reward={reward_env:.3f}  terminated={terminated}  truncated={truncated}  url={current_url}"
        )
        # Log observation details (Gym-style lightweight introspection)
        snapshot_text = obs.get("snapshot", "") or ""
        snap_len = len(snapshot_text)
        snap_preview = (
            snapshot_text[:200] + ("..." if snap_len > 200 else "")
        ).replace("\n", " ")
        print(
            f'[step {step_idx}] obs.url={current_url}  snapshot_len={snap_len}  snapshot_preview="{snap_preview}"'
        )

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

    # Summary similar to common Gym examples: total reward and per-step highlights
    print("\n=== Episode Summary ===")
    print(f"total_reward={total_reward:.3f}  steps={len(trajectory)}")
    if trajectory:
        print(f"final_url={trajectory[-1]['url']}")
    for t in trajectory:
        print(
            f"- step {t['step']}: reward={t['reward']:.3f}, term={t['terminated']}, trunc={t['truncated']}, url={t['url']}"
        )


if __name__ == "__main__":
    main()
