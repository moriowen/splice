"""Prompt assembly by token-ID concatenation.

Two chat formats, picked from the tokenizer's control tokens:

ChatML (Qwen3-8B, the default model), thinking off:

    <|im_start|>system\\n system <|im_end|>\\n<|im_start|>user\\n | chunk_1 | ... | chunk_k |
    `------------------------- prefix ---------------------------'  `-- reused, any order --'
    \\n<question prompt><|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
    `-------------------------------- question ---------------------------------'

Mistral-7B-Instruct-v0.3 (phase 1). v0.3's template has no system turn: system text goes
inside the last ``[INST]`` before the user content.

    [BOS] [INST] system\\n\\n | chunk_1 | ... | chunk_k | \\n<question prompt> [/INST]

Every segment is tokenized once on its own (``add_special_tokens=False``) and prompts are
concatenations of those ids. Never decode and re-encode: the tokenizer can merge tokens
across a join, and the full-prefill reference must see exactly the same ids.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PromptBuilder:
    tokenizer: object

    def __post_init__(self):
        tok = self.tokenizer
        unk = tok.unk_token_id

        def tid(t):
            i = tok.convert_tokens_to_ids(t)
            return None if i is None or (unk is not None and i == unk) else i

        self.im_start, self.im_end = tid("<|im_start|>"), tid("<|im_end|>")
        self.inst, self.inst_end = tid("[INST]"), tid("[/INST]")
        if self.im_start is not None and self.im_end is not None:
            self.format = "chatml"
        elif self.inst is not None and self.inst_end is not None:
            self.format = "mistral"
            self.bos = tok.bos_token_id
        else:
            raise ValueError("tokenizer has neither ChatML (<|im_start|>) nor [INST] control tokens")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _role(self, role: str) -> list[int]:
        return [self.im_start] + self.encode(f"{role}\n")

    def chunk_context(self) -> list[int]:
        """What a chunk is prefilled after when cached alone. It opens the user turn, so the
        chunk's own first token is not treated as the attention sink."""
        if self.format == "chatml":
            return self._role("user")
        return [self.bos, self.inst]

    def prefix(self, system: str) -> list[int]:
        if self.format == "chatml":
            return (self._role("system") + self.encode(system.rstrip("\n")) + [self.im_end]
                    + self.encode("\n") + self._role("user"))
        return [self.bos, self.inst] + self.encode(system.rstrip("\n") + "\n\n")

    def question(self, question_prompt: str) -> list[int]:
        if self.format == "chatml":
            return (self.encode("\n" + question_prompt) + [self.im_end] + self.encode("\n")
                    + self._role("assistant") + self.encode("<think>\n\n</think>\n\n"))
        return self.encode("\n" + question_prompt) + [self.inst_end]

    def full(self, system: str, chunk_ids: list[list[int]], question_prompt: str) -> list[int]:
        ids = self.prefix(system)
        for c in chunk_ids:
            ids += list(c)
        return ids + self.question(question_prompt)

    @property
    def stop_ids(self) -> set[int]:
        ids = {self.tokenizer.eos_token_id}
        if self.format == "chatml":
            ids |= {self.im_end, self.tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        return {i for i in ids if i is not None}
