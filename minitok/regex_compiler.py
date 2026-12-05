"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := alnum | escaped operator char | space | '_' | '.' etc.

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field

from .automata import EPS, NFA

_CLASSES = {"letter": string.ascii_letters, "digit": string.digits}
_CLASS_SYNTAX = re.compile(r"<([A-Za-z_][A-Za-z_0-9]*)>")


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """Suggested AST node. You may use your own representation."""

    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] = field(default_factory=list)


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    position = 0

    def peek() -> str | None:
        return regex[position] if position < len(regex) else None

    def take() -> str:
        nonlocal position
        character = regex[position]
        position += 1
        return character

    def atom() -> _Node:
        nonlocal position
        match = _CLASS_SYNTAX.match(regex, position)
        if match:
            name = match[1]
            if name not in _CLASSES:
                raise RegexSyntaxError(f"unknown shorthand class {match[0]}")
            position = match.end()
            return _Node("class", name)

        character = take()
        if character == "(":
            group = union()
            if peek() != ")":
                raise RegexSyntaxError(f"expected ')' at position {position}")
            take()
            return group
        if character == "\\":
            escaped = peek()
            if escaped is None or escaped not in string.punctuation:
                raise RegexSyntaxError(f"invalid escape at position {position - 1}")
            character = take()
        elif character == "*":
            raise RegexSyntaxError(f"unexpected '*' at position {position - 1}")
        return _Node("literal", character)

    def concat() -> _Node:
        children = []
        while peek() not in (None, "|", ")"):
            child = atom()
            if peek() == "*":
                child = _Node("plus", children=[child])
                while peek() == "*":
                    take()
            children.append(child)
        if not children:
            raise RegexSyntaxError(f"expected an expression at position {position}")
        return children[0] if len(children) == 1 else _Node("concat", children=children)

    def union() -> _Node:
        children = [concat()]
        while peek() == "|":
            take()
            children.append(concat())
        return children[0] if len(children) == 1 else _Node("union", children=children)

    tree = union()
    if peek() is not None:
        raise RegexSyntaxError(f"unexpected ')' at position {position}")
    return tree


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    nfa = NFA()

    def new_state() -> int:
        state = len(nfa.states)
        nfa.states.add(state)
        return state

    def connect(source: int, symbol: str, target: int) -> None:
        nfa.transitions.setdefault(source, {}).setdefault(symbol, set()).add(target)

    def fragment(node: _Node) -> tuple[int, int]:
        if node.kind == "concat":
            parts = [fragment(child) for child in node.children]
            for (_, previous_end), (next_start, _) in zip(parts, parts[1:]):
                connect(previous_end, EPS, next_start)
            return parts[0][0], parts[-1][1]

        start, end = new_state(), new_state()
        if node.kind in ("literal", "class"):
            characters = node.value if node.kind == "literal" else _CLASSES[node.value]
            nfa.alphabet.update(characters)
            for character in characters:
                connect(start, character, end)
        else:
            for child in node.children:
                child_start, child_end = fragment(child)
                connect(start, EPS, child_start)
                connect(child_end, EPS, end)
                if node.kind == "plus":
                    connect(child_end, EPS, child_start)
        return start, end

    nfa.start, accept = fragment(parse(regex))
    nfa.accepts.add(accept)
    return nfa
