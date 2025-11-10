import os

from openai import OpenAI

from browser_gym import KernelBrowserEnv
from browser_gym.reward import UrlContainsGoal
from examples.vision_shared import (
    create_qwen_vision_tools,
    run_vision_tools_episode,
)


def main():
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY")
    )
    model = "qwen/qwen3-vl-8b-instruct"

    env: KernelBrowserEnv = KernelBrowserEnv(
        start_url="https://example.com",
        viewport=(1920, 1080),
        max_steps=5,
        goal=UrlContainsGoal("https://www.iana.org/help/example-domains"),
        step_penalty=-0.1,
    )

    objective = "Open the first link on the page."

    tools = create_qwen_vision_tools()

    total_reward = run_vision_tools_episode(
        env=env,
        client=client,
        model=model,
        objective=objective,
        tools=tools,
        out_dir_prefix="vision-basic",
        placeholder_mapping=None,
        extra_text_instructions=None,
    )

    env.close()
    print("\n=== Episode Summary (vision tools) ===")
    print(f"total_reward={total_reward:.3f}")


if __name__ == "__main__":
    main()
