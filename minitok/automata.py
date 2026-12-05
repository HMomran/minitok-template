"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spec import TokenSpec

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        states = eps_closure(self, {self.start})
        for symbol in s:
            states = _step(self, states, symbol)
            if not states:
                return False
        return not states.isdisjoint(self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for symbol in s:
            target = self.transitions.get(state, {}).get(symbol)
            if target is None:
                return None
            state = target
        return self.accepts.get(state)


@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    closure = set(states)
    pending = list(states)
    while pending:
        state = pending.pop()
        new_states = nfa.transitions.get(state, {}).get(EPS, set()) - closure
        closure.update(new_states)
        pending.extend(new_states)
    return closure


def _step(nfa: NFA, states: set[int] | frozenset[int], symbol: str) -> set[int]:
    targets = {
        target
        for state in states
        for target in nfa.transitions.get(state, {}).get(symbol, ())
    }
    return eps_closure(nfa, targets)


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).
    Transitions are total over `nfa.alphabet`. When reached, the empty
    subset is represented by the non-accepting dead state -1.
    """
    dfa = DFA(alphabet=set(nfa.alphabet))
    alphabet = sorted(dfa.alphabet)
    ranks = {label: index for index, label in enumerate(priority)}
    initial = frozenset(eps_closure(nfa, {nfa.start}))
    ids = {initial: dfa.start}
    pending = [initial]
    while pending:
        subset = pending.pop()
        state = ids[subset]
        dfa.states.add(state)
        labels = {label_of[s] for s in subset & nfa.accepts if s in label_of}
        if labels:
            dfa.accepts[state] = min(labels, key=lambda label: (ranks.get(label, len(ranks)), label))

        row = dfa.transitions[state] = {}
        for symbol in alphabet:
            target = frozenset(_step(nfa, subset, symbol))
            if target not in ids:
                ids[target] = len(ids) if target else -1
                pending.append(target)
            row[symbol] = ids[target]
    return dfa


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex

    combined = NFA(states={0}, transitions={0: {EPS: set()}})
    labels = {}
    for token in spec.tokens:
        nfa = compile_regex(token.regex)
        offset = len(combined.states)
        combined.states.update(state + offset for state in nfa.states)
        combined.alphabet.update(nfa.alphabet)
        combined.transitions[0][EPS].add(nfa.start + offset)
        for source, row in nfa.transitions.items():
            combined.transitions[source + offset] = {
                symbol: {target + offset for target in targets}
                for symbol, targets in row.items()
            }
        for state in nfa.accepts:
            accept = state + offset
            combined.accepts.add(accept)
            labels[accept] = token.name
    return determinize(combined, labels, spec.names)


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skipped = {token.name for token in spec.tokens if token.skip}
    tokens = []
    position = 0
    while position < len(text):
        state = dfa.start
        cursor = position
        end = position
        label = None
        while cursor < len(text):
            target = dfa.transitions.get(state, {}).get(text[cursor])
            if target is None or target == -1:
                break
            state = target
            cursor += 1
            if state in dfa.accepts:
                label = dfa.accepts[state]
                end = cursor
        if label is None:
            raise ScanError(f"no token at position {position}", position)
        if label not in skipped:
            tokens.append(Token(label, text[position:end], position))
        position = end
    return tokens
