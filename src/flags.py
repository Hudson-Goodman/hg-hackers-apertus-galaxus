"""Split a flags string (``BEST_FLAGS`` in run_ablations.sh) into arguments, keeping JSON values whole.

Shell word splitting breaks ``--head-kwargs {"mixer_dim": 512}`` apart at the space, and ``shlex`` alone strips the
JSON's double quotes. Here a ``{...}`` or ``[...]`` that starts a word is taken verbatim up to its matching bracket
(brackets inside JSON strings ignored). Everything else follows ``shlex`` (POSIX) rules, so quoted values work too::

    BEST_FLAGS='--head-type cross_dim --head-kwargs {"mixer_dim": 512}'
    BEST_FLAGS="--head-kwargs '{\"mixer_dim\": 512}' --aux-tokens 17"

CLI: ``python -m src.flags`` reads ``$BEST_FLAGS`` and writes the arguments NUL-separated (for ``read -d ''``).
"""

from __future__ import annotations

import os
import re
import shlex
import sys

_PLACEHOLDER = "__FLAGS_JSON_{}__"


def _json_end(text: str, start: int) -> int:
    """Index of the bracket that closes the one at ``start``."""
    depth, in_string, index = 0, False, start
    while index < len(text):
        char = text[index]
        if in_string:
            if char == "\\":
                index += 1
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise ValueError(f"unbalanced brackets in flags: {text[start:]!r}")


def split_flags(text: str) -> list[str]:
    groups: list[str] = []
    pieces: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in "{[" and (index == 0 or text[index - 1].isspace()):
            end = _json_end(text, index)
            groups.append(text[index : end + 1])
            pieces.append(_PLACEHOLDER.format(len(groups) - 1))
            index = end + 1
        else:
            pieces.append(char)
            index += 1
    pattern = re.compile(r"__FLAGS_JSON_(\d+)__")
    return [pattern.sub(lambda match: groups[int(match.group(1))], token) for token in shlex.split("".join(pieces))]


def main() -> None:
    sys.stdout.write("".join(f"{argument}\0" for argument in split_flags(os.environ.get("BEST_FLAGS", ""))))


if __name__ == "__main__":
    main()
