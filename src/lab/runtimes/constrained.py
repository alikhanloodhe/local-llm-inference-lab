"""Constrained JSON decoding for mlx-lm (E10, DESIGN.md §8 E10), with llguidance 1.9.1.

How it works: at every step, llguidance's matcher knows which tokens can extend the text so far into something the
JSON schema still accepts (it works on the tokenizer's real tokens, so a token like `{"` that spans several characters
is handled exactly). The logits processor sets the logit of every other token to −∞ before sampling, so the sampler
(greedy here) can only pick an allowed token. Once the JSON is complete, only EOS is allowed.

mlx-lm calls a logits processor as processor(tokens, logits), where `tokens` holds the prompt tail processed in the
last prefill step followed by every generated token. The first call marks where generation starts; each later call
feeds the matcher the tokens generated since.

JSON options are llguidance's defaults (flexible whitespace between tokens, ',' and ':' separators), so the model
may pretty-print as it does unconstrained.
"""

from __future__ import annotations

from typing import Any


class JsonConstraint:
    """mlx-lm logits processor enforcing one JSON schema for one generation (make a new one per request)."""

    def __init__(self, ll_tokenizer, schema: dict[str, Any]):
        import llguidance

        grammar = llguidance.LLMatcher.grammar_from_json_schema(schema)
        self.matcher = llguidance.LLMatcher(ll_tokenizer, grammar)
        if self.matcher.is_error():
            raise ValueError(f"llguidance rejected the schema: {self.matcher.get_error()}")
        self._start: int | None = None
        self._consumed = 0
        self.vocab = ll_tokenizer.vocab_size

    def __call__(self, tokens, logits):
        from llguidance.mlx import apply_token_bitmask
        from llguidance.numpy import allocate_token_bitmask, fill_next_token_bitmask

        n = int(tokens.shape[-1])
        if self._start is None:
            self._start = n                                   # nothing generated yet
        new = tokens[self._start + self._consumed:].tolist()
        for t in new:
            if not self.matcher.consume_token(int(t)):
                raise RuntimeError(f"constraint violated by token {t}: {self.matcher.get_error()}")
        self._consumed += len(new)
        mask = allocate_token_bitmask(1, self.vocab)
        fill_next_token_bitmask(self.matcher, mask, 0)
        return apply_token_bitmask(logits, mask)


_TOKENIZERS: dict[int, Any] = {}


def ll_tokenizer_for(mlx_tokenizer, n_vocab: int):
    """llguidance tokenizer for an mlx-lm TokenizerWrapper (cached per tokenizer object). n_vocab = the model's
    logits width (Qwen pads the vocabulary; padded ids are never allowed)."""

    # keyed by object and width (Qwen2.5 7B pads to 152,064, 0.5B-3B to 151,936); the object is kept alive in the
    # cache so its id cannot be reused by a later tokenizer
    key = (id(mlx_tokenizer), n_vocab)
    if key not in _TOKENIZERS:
        import llguidance.hf
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        # unwrap mlx-lm's wrapper only (a transformers fast tokenizer has its own `_tokenizer`: the Rust backend)
        hf = mlx_tokenizer._tokenizer if isinstance(mlx_tokenizer, TokenizerWrapper) else mlx_tokenizer
        _TOKENIZERS[key] = (mlx_tokenizer, llguidance.hf.from_tokenizer(hf, n_vocab=n_vocab))
    return _TOKENIZERS[key][1]
