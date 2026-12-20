"""Lightweight streaming text decoder & turn-level history trimming for interactive CLI chat."""
from __future__ import annotations


class IncrementalTextDecoder:
    """Incrementally decodes BPE/UTF-8 token streams without emitting mid-character U+FFFD mojibake.

    Qwen2.5 uses byte-level BPE where a single Chinese character or Emoji may span 2-4 tokens.
    Holding trailing U+FFFD replacement markers until the remaining byte tokens arrive ensures
    smooth terminal output whose concatenation matches full decode(token_ids) exactly.
    """

    def __init__(self, tokenizer, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.token_ids: list[int] = []
        self.emitted_text: str = ""

    def push(self, token_id: int) -> str:
        self.token_ids.append(int(token_id))
        full = self.tokenizer.decode(
            self.token_ids,
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
        safe = full.rstrip("\ufffd") if full.endswith("\ufffd") else full
        if len(safe) > len(self.emitted_text) and safe.startswith(self.emitted_text):
            delta = safe[len(self.emitted_text) :]
            self.emitted_text = safe
            return delta
        return ""

    def flush(self) -> str:
        full = self.tokenizer.decode(
            self.token_ids,
            skip_special_tokens=self.skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
        if len(full) > len(self.emitted_text) and full.startswith(self.emitted_text):
            delta = full[len(self.emitted_text) :]
            self.emitted_text = full
            return delta
        return ""


def _render_chat_token_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        # Compatible with transformers 5.x BatchEncoding or raw list[int]
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict) and "input_ids" in ids:
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]
    # Minimal fallback for plain tokenizers without a chat template
    parts = [f"{m['role']}: {m['content']}" for m in messages] + ["assistant:"]
    return [int(x) for x in tokenizer.encode("\n".join(parts), add_special_tokens=True)]


def build_trimmed_prompt_ids(
    tokenizer,
    system_prompt: str,
    history: list[dict[str, str]],
    user_text: str,
    max_prompt_tokens: int,
) -> tuple[list[int] | None, list[dict[str, str]], int, int]:
    """Build chat prompt token IDs within max_prompt_tokens by dropping oldest complete turns.

    Args:
        tokenizer: HuggingFace tokenizer supporting apply_chat_template.
        system_prompt: Persistent system instruction preserved across truncations.
        history: List of completed turns [user0, assistant0, user1, assistant1, ...].
        user_text: Current user input string.
        max_prompt_tokens: Strict upper bound for prompt length (max_cache_len - max_new - safety_margin).

    Returns:
        (prompt_ids_or_None, kept_history, dropped_turns, prompt_len)
        If even the single current user input (with system prompt and empty history) exceeds
        max_prompt_tokens, prompt_ids_or_None is None so the caller can show a friendly warning.
    """
    if max_prompt_tokens < 1:
        raise ValueError(f"max_prompt_tokens 必须为正整数，收到 {max_prompt_tokens}")

    kept = list(history)
    dropped_turns = 0
    sys_msg = [{"role": "system", "content": system_prompt}] if system_prompt else []
    cur_msg = [{"role": "user", "content": user_text}]

    while True:
        ids = _render_chat_token_ids(tokenizer, sys_msg + kept + cur_msg)
        if len(ids) <= max_prompt_tokens:
            return ids, kept, dropped_turns, len(ids)
        if len(kept) >= 2:
            kept = kept[2:]
            dropped_turns += 1
        elif len(kept) == 1:
            kept = []
            dropped_turns += 1
        else:
            return None, [], dropped_turns, len(ids)
