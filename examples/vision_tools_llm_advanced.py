import argparse
import os

from openai import OpenAI

from browser_gym import KernelBrowserEnv
from browser_gym.reward import AllGoalsGoal, HtmlContainsGoal, UrlInSetGoal
from examples.vision_shared import (
    create_qwen_vision_tools,
    run_vision_tools_episode,
)


def main():
    parser = argparse.ArgumentParser(
        description="Vision tools LLM advanced example with placeholders."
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

    # Sensitive values mapping: tokens -> actual secrets
    # Keep tokens generic so this can be reused for any placeholder mapping.
    sensitive_mapping = {
        "USERNAME": args.username,
        "PASSWORD": args.password,
    }

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY")
    )
    model = args.model

    env: KernelBrowserEnv = KernelBrowserEnv(
        start_url="https://news.ycombinator.com",
        viewport=(args.viewport_w, args.viewport_h),
        max_steps=args.max_steps,
        action_history_length=max(0, int(args.action_history_length)),
        # Secrets map used by the environment for substitution/redaction
        secrets_map={
            "USERNAME": args.username,
            "PASSWORD": args.password,
        },
        # Conjunctive success: on home/news URL AND page shows the username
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

    tools = create_qwen_vision_tools()

    # Instruct the LLM on placeholder policy; it MUST avoid sending raw secrets.
    placeholder_instructions = (
        "When you need to type credentials or other sensitive values, you MUST use placeholder tokens "
        "instead of literal values. Use the exact tokens: USERNAME and PASSWORD. Do not reveal or echo "
        "the actual sensitive values. Only include these placeholders in your tool calls.\n"
        "Examples:\n"
        '- To input username: use the "type" tool with text "USERNAME"\n'
        '- To input password: use the "type" tool with text "PASSWORD"\n'
        "The system will substitute these placeholders at execution time."
    )

    objective = (
        "Log in using the provided credentials. Use placeholders only in your tool calls: "
        "USERNAME for the username and PASSWORD for the password."
    )

    total_reward = run_vision_tools_episode(
        env=env,
        client=client,
        model=model,
        objective=objective,
        tools=tools,
        out_dir_prefix="vision-advanced",
        placeholder_mapping=sensitive_mapping,
        extra_text_instructions=placeholder_instructions,
    )

    env.close()
    print("\n=== Episode Summary (vision tools advanced) ===")
    print(f"total_reward={total_reward:.3f}")


if __name__ == "__main__":
    main()
