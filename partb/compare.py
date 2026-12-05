"""Compare the two tokenizers and the optional scratch BPE on one corpus.

Run from the repository root with: python -m partb.compare
"""

from collections import Counter
from pathlib import Path

import tiktoken

from minitok.automata import build_token_dfa, scan
from minitok.bpe_from_scratch import decode, encode, train_bpe
from minitok.spec import load_spec

MERGE_COUNT = 40
SAMPLES = (
    "sesquipedalian",
    "preprocessing_window_size_2026",
    "987654321",
    "3.1415926",
    "🙂",
    "🚀",
)


def main() -> None:
    directory = Path(__file__).resolve().parent
    corpus = (directory / "corpus.txt").read_bytes()
    text = corpus.decode("utf-8")
    spec = load_spec(directory / "tokens.json")
    dfa = build_token_dfa(spec)
    lexer_tokens = scan(dfa, spec, text)

    encoding = tiktoken.get_encoding("cl100k_base")
    ids = encoding.encode(text)
    if encoding.decode(ids) != text:
        raise ValueError("cl100k_base round trip failed")

    merges = train_bpe(text, MERGE_COUNT)
    scratch_tokens = encode(text, merges)
    if decode(scratch_tokens) != text:
        raise ValueError("scratch BPE round trip failed")

    emitted_types = {token.type for token in lexer_tokens}
    observed_lexemes = {token.lexeme for token in lexer_tokens}
    scratch_vocab = set(text) | {left + right for left, right in merges}
    print(f"Corpus: {len(corpus)} UTF-8 bytes, {len(text)} characters")
    print(f"Lexer: {len(spec.tokens)} classes ({len(emitted_types)} emitted), "
          f"{len(lexer_tokens)} tokens, {len(observed_lexemes)} distinct lexemes")
    print(f"cl100k_base: {len(encoding.token_byte_values())} mergeable entries, "
          f"{len(encoding.special_tokens_set)} special entries, "
          f"{len(ids)} tokens, {len(set(ids))} distinct IDs")
    print(f"Scratch BPE: {len(set(text))} initial characters, "
          f"{len(merges)} merges, {len(scratch_vocab)} learned vocabulary entries, "
          f"{len(scratch_tokens)} tokens, {len(set(scratch_tokens))} distinct pieces")
    print(f"First eight scratch merges: {merges[:8]!r}")
    for sample in SAMPLES:
        # Measure the first occurrence in context, including a preceding space
        # when present. cl100k_base may attach it to the next piece.
        offset = text.index(sample)
        start = offset - 1 if offset > 0 and text[offset - 1] == " " else offset
        excerpt = text[start:offset + len(sample)]
        lexical = [(token.type, token.lexeme) for token in scan(dfa, spec, excerpt)]
        pieces = [encoding.decode_single_token_bytes(i) for i in encoding.encode(excerpt)]
        print(f"{excerpt!r}: {lexical!r} | {pieces!r} | {encode(excerpt, merges)!r}")


if __name__ == "__main__":
    main()
