r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>|<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\\+|-|\\*|/|<|>", "skip": false}
  ]
}

Regex syntax (a small extension of Sipser §1.3):
  literals          letters, digits, and the operator characters + - * / < > =
                    when they are NOT acting as operators (use \\ to escape
                    operator chars: \\* means literal asterisk)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


def _reject_json_constant(constant: str) -> None:
    raise ValueError(f"invalid JSON constant {constant!r}")


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    from .regex_compiler import RegexSyntaxError, parse

    try:
        if isinstance(source, str) and source.lstrip().startswith(("{", "[")):
            try:
                data = json.loads(source, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as inline_error:
                # A filename can also begin with an opening brace or bracket.
                try:
                    contents = Path(source).read_text(encoding="utf-8")
                except (OSError, ValueError):
                    raise inline_error from None
                data = json.loads(contents, parse_constant=_reject_json_constant)
        else:
            contents = Path(source).read_text(encoding="utf-8")
            data = json.loads(contents, parse_constant=_reject_json_constant)
    except RecursionError as exc:
        raise SpecError("token specification JSON is nested too deeply") from exc
    except (OSError, ValueError) as exc:
        raise SpecError(f"cannot read token specification: {exc}") from exc

    entries = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise SpecError("'tokens' must be a non-empty list")

    spec = TokenSpec()
    names = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SpecError(f"token {index} must be an object")
        name = entry.get("name")
        regex = entry.get("regex")
        skip = entry.get("skip", False)
        if not isinstance(name, str) or not name.strip():
            raise SpecError(f"token {index} needs a non-empty name")
        if name in names:
            raise SpecError(f"duplicate token name {name!r}")
        if not isinstance(regex, str) or not regex:
            raise SpecError(f"token {name!r} needs a non-empty regex")
        if not isinstance(skip, bool):
            raise SpecError(f"token {name!r} must have a boolean 'skip'")
        try:
            # The grammar has no empty atom or zero-occurrence operator.
            parse(regex)
        except (RegexSyntaxError, RecursionError) as exc:
            raise SpecError(f"token {name!r}: {exc}") from exc
        names.add(name)
        spec.tokens.append(TokenClass(name, regex, skip))
    return spec
