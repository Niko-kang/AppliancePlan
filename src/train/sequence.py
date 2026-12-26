"""Length limits for a supervised sequence with an indivisible visual prompt."""


def limit_response(prompt_tokens, answer_tokens, max_length, sample_index):
    """Keep the complete prompt and at least one target token."""
    if max_length <= 0:
        raise ValueError("max_seq_length must be positive")
    room = max_length - prompt_tokens
    if room < 1 or answer_tokens < 1:
        raise ValueError(
            f"Sample {sample_index}: no supervised tokens fit after the complete "
            f"prompt ({prompt_tokens} tokens, max_seq_length={max_length}). "
            "Reduce image resolution or increase the sequence limit."
        )
    return min(room, answer_tokens)
