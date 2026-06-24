def format_reasoning_chain(chain: list[str]) -> str:
    return "\n".join(f"{idx + 1}. {step}" for idx, step in enumerate(chain))
