"""OPTIONAL: let Claude make the agent's control decisions.

The deterministic loop in orchestrator.py already works. This module shows how
to hand the *decisions* (how many to fetch next, whether to stop, whether to
loosen/tighten thresholds when too much is being rejected) to an LLM.

Requires:  pip install anthropic  ;  export ANTHROPIC_API_KEY=...

Integration: inside build_dataset's loop, instead of computing batch_n
arithmetically, call plan_next_action(state) and act on the returned dict.
"""
from __future__ import annotations
import json, os

SYSTEM = (
    "You are the controller of an autonomous computer-vision dataset builder. "
    "Each turn you get the run state and decide the next action. Respond with "
    "ONLY a JSON object, no prose, with keys: "
    '{"action": "fetch"|"stop", "batch_size": int, "reason": str}. '
    "Fetch more when below target; size the batch so that, given the observed "
    "accept rate, you reach the target soon without massive overshoot. Stop "
    "once the target is met or progress has stalled."
)


def plan_next_action(state: dict) -> dict:
    """state = {target, accepted, last_batch, last_yield, reject_reasons,
                iteration, max_iterations}. Returns the decision dict."""
    import anthropic
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(state)}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # safe fallback if the model returns something unparseable
        remaining = max(0, state["target"] - state["accepted"])
        return {"action": "stop" if remaining == 0 else "fetch",
                "batch_size": max(1, remaining), "reason": "fallback"}


if __name__ == "__main__":
    demo = {"target": 1000, "accepted": 640, "last_batch": 800,
            "last_yield": 0.8, "reject_reasons": {"low_confidence": 90,
            "bad_format": 70}, "iteration": 1, "max_iterations": 25}
    print(plan_next_action(demo))
