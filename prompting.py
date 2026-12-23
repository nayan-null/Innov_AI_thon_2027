"""The one chat format used by training and inference."""

SYSTEM_PROMPT = (
    "Solve the puzzle. Reason briefly, step by step. Finish with a last line "
    "`ANSWER: <answer>` that contains only the answer."
)
CHAT_KWARGS = {"enable_thinking": False}


def build_messages(puzzle: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": puzzle},
    ]
