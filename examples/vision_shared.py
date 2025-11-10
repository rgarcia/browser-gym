import base64
import json
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from browser_gym.types import (
    ActionPayload,
    ClickAction,
    KeysAction,
    MoveAction,
    ScrollAction,
    TypeTextAction,
)


def normalize_bbox_to_image(
    bbox_list, padded_w: int, padded_h: int, iw: int, ih: int
) -> tuple[int, int, int, int, int, int]:
    """
    Normalize bbox_2d possibly in 0..1000 space into image pixel space, clamp to bounds,
    and return (x1, y1, x2, y2, cx, cy).
    """
    if not (isinstance(bbox_list, list) and len(bbox_list) == 4):
        raise ValueError("bbox_2d must be a 4-element list")
    x1, y1, x2, y2 = [float(v) for v in bbox_list]
    if 0 <= x1 <= 1000 and 0 <= x2 <= 1000 and 0 <= y1 <= 1000 and 0 <= y2 <= 1000:
        x1 = (x1 / 1000.0) * padded_w
        x2 = (x2 / 1000.0) * padded_w
        y1 = (y1 / 1000.0) * padded_h
        y2 = (y2 / 1000.0) * padded_h
    x1 = int(round(max(0, min(iw - 1, x1))))
    y1 = int(round(max(0, min(ih - 1, y1))))
    x2 = int(round(max(0, min(iw - 1, x2))))
    y2 = int(round(max(0, min(ih - 1, y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    cx = int(round((x1 + x2) / 2.0))
    cy = int(round((y1 + y2) / 2.0))
    return x1, y1, x2, y2, cx, cy


def encode_image_to_base64(
    image: np.ndarray,
) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """
    Preprocess for Qwen-VL:
    - Ensure dimensions are multiples of 32 by padding on a white background (no distortion).
    - Encode as PNG base64.
    Inspired by Qwen preprocessing guidance and reference example.
    """
    im = Image.fromarray(image.astype(np.uint8))
    width, height = im.size
    new_w = ((width + 31) // 32) * 32
    new_h = ((height + 31) // 32) * 32
    if new_w != width or new_h != height:
        canvas = Image.new("RGB", (new_w, new_h), (255, 255, 255))
        canvas.paste(im, (0, 0))
        im = canvas
    buf = BytesIO()
    im.save(buf, format="PNG")
    return (
        base64.b64encode(buf.getvalue()).decode("utf-8"),
        (width, height),
        (new_w, new_h),
    )


def create_qwen_vision_tools() -> list[dict[str, Any]]:
    """
    Tools compatible with qwen/qwen3-vl-* that operate with 2D bounding boxes.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "bbox_click",
                "description": (
                    "Provide a bounding box around the intended click target in the image. "
                    "Use bbox_2d: [x1, y1, x2, y2]. You may use a 0..1000 scale; it will be scaled to the model image size. "
                    "The system will click the center with a single left click."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_2d": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "text": {"type": "string"},
                    },
                    "required": ["bbox_2d"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bbox_move",
                "description": (
                    "Move the mouse to the center of a bounding box bbox_2d: [x1, y1, x2, y2]. "
                    "You may use a 0..1000 scale; it will be scaled to the model image size."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bbox_2d": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    },
                    "required": ["bbox_2d"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "type",
                "description": "Type literal text",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "keys",
                "description": "Press key combinations",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "keys": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["keys"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bbox_scroll",
                "description": (
                    "Scroll at the center of a bounding box bbox_2d: [x1, y1, x2, y2] with delta values. "
                    "You may use a 0..1000 scale for the box; it will be scaled to the model image size."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "delta_x": {"type": "integer"},
                        "delta_y": {"type": "integer"},
                        "bbox_2d": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    },
                    "required": ["bbox_2d", "delta_y"],
                },
            },
        },
    ]


def substitute_placeholders(text: str, mapping: Optional[Dict[str, str]]) -> str:
    """
    Replace placeholder tokens in the provided text with sensitive values.
    - Matches whole tokens like USERNAME, PASSWORD, or wrapped forms <USERNAME>, {USERNAME}, {{USERNAME}}.
    - Case-sensitive by default to avoid accidental replacements.
    """
    if not mapping:
        return text
    replaced = text
    for key, value in mapping.items():
        # Whole token boundaries, plus common wrapper variants
        patterns: Iterable[str] = (
            rf"\b{re.escape(key)}\b",
            rf"<{re.escape(key)}>",
            rf"\{{{re.escape(key)}\}}",
            rf"\{{\{{\s*{re.escape(key)}\s*\}}\}}",
        )
        for pat in patterns:
            replaced = re.sub(pat, value, replaced)
    return replaced


def build_action_and_overlay(
    tool_name: str,
    args: Dict[str, Any],
    padded_w: int,
    padded_h: int,
    obs_image: np.ndarray,
    placeholder_mapping: Optional[Dict[str, str]] = None,
) -> tuple[ActionPayload, Image.Image]:
    """
    Build a typed ActionPayload for the environment and an overlay image for logging.
    For 'type' actions: uses placeholders for the overlay (to avoid leaking secrets),
    but substitutes sensitive values in the sent action payload.
    """
    im_before = Image.fromarray(obs_image.astype(np.uint8))
    draw = ImageDraw.Draw(im_before)
    iw, ih = im_before.size

    if tool_name == "bbox_click":
        x1, y1, x2, y2, cx, cy = normalize_bbox_to_image(
            args.get("bbox_2d", []), padded_w, padded_h, iw, ih
        )
        color = (255, 0, 0)
        width_px = 3
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=width_px)
        size = 10
        draw.line((cx - size, cy, cx + size, cy), fill=color, width=width_px)
        draw.line((cx, cy - size, cx, cy + size), fill=color, width=width_px)
        action_model = ClickAction(
            type="click", x=cx, y=cy, button="left", num_clicks=1
        )
    elif tool_name == "bbox_move":
        x1, y1, x2, y2, cx, cy = normalize_bbox_to_image(
            args.get("bbox_2d", []), padded_w, padded_h, iw, ih
        )
        color = (255, 0, 0)
        width_px = 3
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=width_px)
        action_model = MoveAction(type="move", x=cx, y=cy)
    elif tool_name == "bbox_scroll":
        x1, y1, x2, y2, cx, cy = normalize_bbox_to_image(
            args.get("bbox_2d", []), padded_w, padded_h, iw, ih
        )
        color = (255, 0, 0)
        width_px = 3
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=width_px)
        dx = int(args.get("delta_x", 0)) if "delta_x" in args else 0
        dy = int(args.get("delta_y", 0)) if "delta_y" in args else 0
        action_model = ScrollAction(type="scroll", x=cx, y=cy, delta_x=dx, delta_y=dy)
    elif tool_name == "type":
        # Keep overlay text placeholder-safe
        placeholder_text = f"TYPE: {str(args.get('text', ''))[:80]}"
        font = None
        font_size = max(16, int(ih * 0.06))  # ~6% of image height
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except Exception:
            try:
                # Fallback to default bitmap font (size fixed)
                font = ImageFont.load_default()
            except Exception:
                font = None
        try:
            if font is not None:
                bbox_txt = draw.textbbox((0, 0), placeholder_text, font=font)
            else:
                bbox_txt = draw.textbbox((0, 0), placeholder_text)
            tw, th = bbox_txt[2] - bbox_txt[0], bbox_txt[3] - bbox_txt[1]
        except Exception:
            tw, th = (len(placeholder_text) * 6, 12)
        padding = max(6, int(font_size * 0.3)) if font is not None else 6
        x0, y0 = 5, ih - th - padding - 5
        x1b, y1b = x0 + tw + 2 * padding, y0 + th + 2 * padding
        draw.rectangle([x0, y0, x1b, y1b], fill=(0, 0, 0))
        if font is not None:
            draw.text(
                (x0 + padding, y0 + padding),
                placeholder_text,
                fill=(255, 255, 255),
                font=font,
            )
        else:
            draw.text(
                (x0 + padding, y0 + padding),
                placeholder_text,
                fill=(255, 255, 255),
            )

        # Send placeholders as-is; the environment will substitute secrets at dispatch time.
        action_model = TypeTextAction(type="type", text=str(args.get("text", "")))
    elif tool_name == "keys":
        keys_list = args.get("keys", [])
        if not isinstance(keys_list, list):
            raise ValueError("keys must be a list of strings")
        overlay_text = f"KEYS: {', '.join(map(str, keys_list))[:80]}"
        try:
            bbox_txt = draw.textbbox((0, 0), overlay_text)
            tw, th = bbox_txt[2] - bbox_txt[0], bbox_txt[3] - bbox_txt[1]
        except Exception:
            tw, th = (len(overlay_text) * 6, 12)
        padding = 6
        x0, y0 = 5, ih - th - padding - 5
        x1b, y1b = x0 + tw + 2 * padding, y0 + th + 2 * padding
        draw.rectangle([x0, y0, x1b, y1b], fill=(0, 0, 0))
        draw.text((x0 + padding, y0 + padding), overlay_text, fill=(255, 255, 255))
        action_model = KeysAction(type="keys", keys=[str(k) for k in keys_list])
    else:
        raise ValueError(f"Unsupported tool name: {tool_name}")

    return action_model, im_before


def run_vision_tools_episode(
    *,
    env,
    client,
    model: str,
    objective: str,
    tools: list[dict[str, Any]],
    out_dir_prefix: str,
    placeholder_mapping: Optional[Dict[str, str]] = None,
    extra_text_instructions: Optional[str] = None,
) -> float:
    """
    Generic episode runner for Qwen-VL style tool use.
    - placeholder_mapping: mapping of placeholder token -> sensitive value, used only at execution time.
    - extra_text_instructions: appended to the user message to guide the model (e.g., placeholder policy).
    """
    obs, info = env.reset()

    out_dir = Path(".tmp") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    total_reward = 0.0
    step_count = 0

    while True:
        img_b64, (orig_w, orig_h), (padded_w, padded_h) = encode_image_to_base64(
            obs["image"]
        )

        instruction_text = (
            f"Objective: {objective}\nYou can select from the available tools."
        )
        if extra_text_instructions:
            instruction_text = f"{instruction_text}\n{extra_text_instructions}"

        # Include recent actions from observation if present
        recent_actions_json = str(obs.get("recent_actions", "") or "")
        recent_actions_block = None
        if recent_actions_json:
            # Keep prompt budget in check
            ra_preview = recent_actions_json[:3000]
            recent_actions_block = {
                "type": "text",
                "text": f"Recent actions (most recent first):\n{ra_preview}",
            }

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            }
        ]
        if recent_actions_block is not None:
            messages[0]["content"].insert(1, recent_actions_block)

        completion = client.chat.completions.create(
            model=model, messages=messages, tools=tools
        )
        choice = completion.choices[0]

        tool_calls = list(choice.message.tool_calls or [])
        if not tool_calls:
            # Treat missing tool calls as a noop step in the environment (failure from env perspective)
            noop_payload = {"type": "noop"}
            obs, reward, terminated, truncated, info = env.step(
                json.dumps(noop_payload)
            )
            total_reward += float(reward or 0.0)
            step_count += 1
            url = obs.get("url", "")
            snapshot_text = obs.get("snapshot", "") or ""
            snap_len = len(snapshot_text)
            snap_preview = (
                snapshot_text[:200] + ("..." if snap_len > 200 else "")
            ).replace("\n", " ")
            print(
                f"[step {step_count} call -] reward={reward:.3f} terminated={terminated} truncated={truncated} url={url}"
            )
            print(
                f'[step {step_count} call -] obs.url={url} snapshot_len={snap_len} snapshot_preview="{snap_preview}"'
            )
            if terminated or truncated or step_count >= env.max_steps:
                break
            continue

        done = False
        for call_idx, call in enumerate(tool_calls):
            name = call.function.name
            args_str = call.function.arguments or "{}"
            try:
                args = json.loads(args_str)
            except Exception as e:
                raise ValueError(f"tool arg parse error: {e}; arguments={args_str!r}")

            action_model, overlay_im = build_action_and_overlay(
                name, args, padded_w, padded_h, obs["image"], placeholder_mapping
            )

            payload = action_model.model_dump()
            try:
                action_str = json.dumps(payload)
                if len(action_str) > 300:
                    action_str = action_str[:300] + " ... <truncated>"
            except Exception:
                action_str = str(payload)
            print(f"[step {step_count} call {call_idx}] action={action_str}")

            try:
                name_idx = step_count
                suffix = "" if call_idx == 0 else f"-call-{call_idx}"
                overlay_im.save(out_dir / f"step-{name_idx}-obs{suffix}.png")
            except Exception:
                pass

            obs, reward, terminated, truncated, info = env.step(json.dumps(payload))
            total_reward += float(reward or 0.0)
            step_count += 1

            if terminated:
                try:
                    im_final = Image.fromarray(obs["image"].astype(np.uint8))
                    im_final.save(out_dir / "step-terminated.png")
                except Exception:
                    pass

            url = obs.get("url", "")
            snapshot_text = obs.get("snapshot", "") or ""
            snap_len = len(snapshot_text)
            snap_preview = (
                snapshot_text[:200] + ("..." if snap_len > 200 else "")
            ).replace("\n", " ")
            print(
                f"[step {step_count} call {call_idx}] reward={reward:.3f} terminated={terminated} truncated={truncated} url={url}"
            )
            print(
                f'[step {step_count} call {call_idx}] obs.url={url} snapshot_len={snap_len} snapshot_preview="{snap_preview}"'
            )

            if terminated or truncated or step_count >= env.max_steps:
                done = True
                break

        if done:
            break

    return total_reward
