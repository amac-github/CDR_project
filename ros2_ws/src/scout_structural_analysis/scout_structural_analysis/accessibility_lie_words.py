# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from __future__ import annotations

"""Formal Lie-word generation helpers for accessibility analysis.

This module enumerates the *combinatorial structure* of iterated Lie brackets
built from the drift field `f` and input fields `g1, g2, ...`.

It does not compute the brackets on a specific model. Instead, it creates a
tree representation of words such as:

- `g1`
- `[f,g1]`
- `[f,[f,g1]]`
- `[g1,[f,g2]]`

Higher-level accessibility modules can then map those formal words to actual
vector fields.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LieWord:
    """Immutable tree representation of one Lie word / nested Lie bracket."""

    key: tuple
    label: str
    order: int
    contains_drift: bool
    left: "LieWord | None" = None
    right: "LieWord | None" = None
    symbol: str | None = None

    @property
    def is_generator(self) -> bool:
        """Return `True` if this word is a primitive generator like `f` or `g1`."""
        return self.symbol is not None

    @property
    def support_symbols(self) -> tuple[str, ...]:
        """Return the sorted set of generator symbols appearing in the word."""
        symbols: set[str] = set()
        self._collect_symbols(symbols)
        return tuple(sorted(symbols))

    def _collect_symbols(self, symbols: set[str]) -> None:
        """Recursively collect the generator support of the Lie-word tree."""
        if self.symbol is not None:
            symbols.add(self.symbol)
            return
        if self.left is not None:
            self.left._collect_symbols(symbols)
        if self.right is not None:
            self.right._collect_symbols(symbols)

# Canonical generator order used for validation and deterministic sorting.
GENERATOR_ORDER = ("f", "g1", "g2", "g3", "g4")
GENERATOR_POSITION = {symbol: idx for idx, symbol in enumerate(GENERATOR_ORDER)}


def generator_word(symbol: str) -> LieWord:
    """Build a generator-level Lie word from one symbol such as `f` or `g1`."""
    if symbol not in GENERATOR_POSITION:
        raise ValueError(f"Unsupported Lie generator: {symbol}")
    return LieWord(
        key=("gen", symbol),
        label=symbol,
        order=1,
        contains_drift=(symbol == "f"),
        symbol=symbol,
    )


def bracket_word(left: LieWord, right: LieWord) -> LieWord:
    """Build the formal Lie bracket `[left, right]`."""
    return LieWord(
        key=("br", left.key, right.key),
        label=f"[{left.label},{right.label}]",
        order=left.order + right.order,
        contains_drift=left.contains_drift or right.contains_drift,
        left=left,
        right=right,
    )


def lie_word_sort_key(word: LieWord) -> tuple:
    """Return a deterministic ordering key for Lie words."""
    if word.is_generator:
        return (word.order, 0, GENERATOR_POSITION[word.symbol], word.label)
    return (word.order, 1, word.label)


def lie_word_less(left: LieWord, right: LieWord) -> bool:
    """Strict order relation used by the Hall-style admissibility rule."""
    return lie_word_sort_key(left) < lie_word_sort_key(right)


def lie_word_leq(left: LieWord, right: LieWord) -> bool:
    """Non-strict order relation used by the Hall-style admissibility rule."""
    return lie_word_sort_key(left) <= lie_word_sort_key(right)


def _is_exact_zero_word(word: LieWord) -> bool:
    """Return `True` for Lie words that are structurally discarded as zero.

    The eliminations encoded here reflect the assumptions used by the package:

    - `[a, a] = 0` by antisymmetry of the Lie bracket;
    - brackets containing only input fields are skipped in the restricted
      drift-input setting adopted by these accessibility generators;
    - direct brackets between two pure input generators are therefore dropped.
    """
    if word.is_generator:
        return False
    if word.left is None or word.right is None:
        return False
    if word.left.key == word.right.key:
        return True
    if not word.contains_drift:
        return True
    if word.left.is_generator and word.right.is_generator:
        if word.left.symbol != "f" and word.right.symbol != "f":
            return True
    return False


def _hall_bracket_is_admissible(left: LieWord, right: LieWord) -> bool:
    """Check whether `[left, right]` is admissible in the Hall-style scheme.

    The condition implemented is the usual Hall-basis rule:

    - `left < right`
    - and, if `right = [r1, r2]`, then `r1 <= left`
    """
    if not lie_word_less(left, right):
        return False
    if right.is_generator:
        return True
    if right.left is None:
        return False
    return lie_word_leq(right.left, left)


def _normalized_input_symbols(input_symbols: tuple[str, ...] | None) -> tuple[str, ...]:
    """Validate and normalize the chosen input-generator alphabet.

    Callers specify only input fields here; the drift `f` is handled
    separately when needed.
    """
    if input_symbols is None:
        return tuple(symbol for symbol in GENERATOR_ORDER if symbol != "f")
    normalized = tuple(str(symbol).strip() for symbol in input_symbols if str(symbol).strip())
    if not normalized:
        raise ValueError("input_symbols must contain at least one non-empty generator label")
    unsupported = [symbol for symbol in normalized if symbol == "f" or symbol not in GENERATOR_POSITION]
    if unsupported:
        raise ValueError(f"Unsupported input Lie generators: {unsupported}")
    duplicates = len(set(normalized)) != len(normalized)
    if duplicates:
        raise ValueError("input_symbols must not contain duplicates")
    return tuple(sorted(normalized, key=lambda symbol: GENERATOR_POSITION[symbol]))


def _initial_input_generators(input_symbols: tuple[str, ...] | None = None) -> tuple[LieWord, ...]:
    """Return the initial input-field generators as `LieWord` objects."""
    return tuple(generator_word(symbol) for symbol in _normalized_input_symbols(input_symbols))


def _initial_full_generators(input_symbols: tuple[str, ...] | None = None) -> tuple[LieWord, ...]:
    """Return the full generator set consisting of `f` plus the input fields."""
    return (generator_word("f"), *_initial_input_generators(input_symbols))


def _generate_restricted_generations(max_order: int, input_symbols: tuple[str, ...] | None = None) -> tuple[tuple[LieWord, ...], ...]:
    """Generate only the drift-input chain `ad_f^k g_i` style Lie words.

    In this restricted mode, each new generation is formed only by bracketing
    the drift `f` with the previous frontier. Input-input brackets are never
    introduced.
    """
    if max_order <= 0:
        return tuple()
    drift = generator_word("f")
    frontier = list(_initial_input_generators(input_symbols))
    generations: list[tuple[LieWord, ...]] = [tuple(frontier)]
    for _order in range(2, max_order + 1):
        next_generation: list[LieWord] = []
        seen: set[tuple] = set()
        for word in frontier:
            # Build the next iterated adjoint `[f, word]`.
            candidate = bracket_word(drift, word)
            if candidate.key in seen or _is_exact_zero_word(candidate):
                continue
            seen.add(candidate.key)
            next_generation.append(candidate)
        generations.append(tuple(next_generation))
        frontier = next_generation
    return tuple(generations)


def _generate_hall_generations(max_order: int, input_symbols: tuple[str, ...] | None = None) -> tuple[tuple[LieWord, ...], ...]:
    """Generate Lie words order-by-order using a Hall-style admissibility rule.

    Compared with the restricted generator, this mode also allows admissible
    input-involving brackets, while keeping the generated family canonical and
    duplicate-free.
    """
    if max_order <= 0:
        return tuple()

    order_buckets: dict[int, list[LieWord]] = {1: list(_initial_full_generators(input_symbols))}
    seen: set[tuple] = {word.key for word in order_buckets[1]}

    for order in range(2, max_order + 1):
        words: list[LieWord] = []
        for left_order in range(1, order):
            right_order = order - left_order
            for left in order_buckets.get(left_order, []):
                for right in order_buckets.get(right_order, []):
                    if not _hall_bracket_is_admissible(left, right):
                        continue
                    candidate = bracket_word(left, right)
                    if candidate.key in seen or _is_exact_zero_word(candidate):
                        continue
                    seen.add(candidate.key)
                    words.append(candidate)
        words.sort(key=lie_word_sort_key)
        order_buckets[order] = words

    generations = [tuple(order_buckets[order]) for order in range(1, max_order + 1)]
    return tuple(generations)


def generate_lie_word_generations(
    max_order: int,
    *,
    include_input_brackets: bool = True,
    input_symbols: tuple[str, ...] | None = None,
) -> tuple[tuple[LieWord, ...], ...]:
    """Generate Lie-word generations up to the requested order.

    The result is grouped by order, so the `k`-th tuple contains the words of
    order `k + 1`.

    - `include_input_brackets=True` uses the richer Hall-style generator;
    - `include_input_brackets=False` keeps only the repeated drift-input chain.
    """
    max_order = int(max_order)
    if max_order < 0:
        raise ValueError("max_order must be non-negative")
    normalized_input_symbols = _normalized_input_symbols(input_symbols)
    if include_input_brackets:
        return _generate_hall_generations(max_order, input_symbols=normalized_input_symbols)
    return _generate_restricted_generations(max_order, input_symbols=normalized_input_symbols)
