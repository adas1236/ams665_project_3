import pickle
import regex as re
from typing import Iterable, Iterator
from functools import lru_cache

CONTRACTIONS = ("s", "d", "m", "t", "ll", "ve", "re")

PRETOK_PAT = re.compile(
    rf"'(?:{'|'.join(CONTRACTIONS)})"
    rf"| ?\p{{L}}+"
    rf"| ?\p{{N}}+"
    rf"| ?[^\s\p{{L}}\p{{N}}]+"
    rf"|\s+(?!\S)"
    rf"|\s+"
)

MAX_CONTRACTION_LEN = 1 + max(map(len, CONTRACTIONS))


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.merges = merges

        true_vocab = vocab

        if special_tokens:
            i = 0
            for token in special_tokens:
                if token.encode('utf-8') not in vocab.values():
                    true_vocab[len(vocab) + i] = token.encode('utf-8')
                    i += 1

        self.vocab = true_vocab
        self.special_tokens = special_tokens

        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

        self.pair_to_merge = {
            (self.inverse_vocab[k[0]], self.inverse_vocab[k[1]]): (i, self.inverse_vocab[k[0] + k[1]]) for i, k in enumerate(self.merges)
        }

        if special_tokens:
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)

            self._special_pattern = re.compile(
                "|".join(
                    re.escape(token)
                    for token in sorted_special_tokens
                )
            )

            max_special_len = max(len(token) for token in sorted_special_tokens)
        else:
            self._special_pattern = None
            max_special_len = 0

        self._stream_guard = max(MAX_CONTRACTION_LEN, max_special_len) - 1

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)
        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def _pretokenize(self, text):
        parsed_chunks = []

        if self.special_tokens:
            special_pattern = "|".join(
                "(" + re.escape(token) + ")"
                for token in sorted(self.special_tokens, key=len, reverse=True)
            )

            last_idx = 0

            for match in re.finditer(special_pattern, text):
                match_start, match_end = match.span()

                if match_start > last_idx:
                    text_chunk = text[last_idx : match_start]
                    parsed_chunks.append({
                        "type": "text",
                        "content": text_chunk,
                    })

                special_token = match.group()
                parsed_chunks.append({
                    "type": "special_token",
                    "content": special_token,
                })

                last_idx = match_end

            if last_idx < len(text):
                text_chunk = text[last_idx : ]
                parsed_chunks.append({
                    "type": "text",
                    "content": text_chunk,
                })
        else:
            parsed_chunks.append({
                "type": "text",
                "content": text,
            })

        pretokens_to_tokenize = set()
        pretok_seq = []

        for chunk in parsed_chunks:
            if chunk["type"] == "special_token":
                pretok_seq.append(self.inverse_vocab[chunk['content'].encode('utf-8')])
            if chunk["type"] == "text":
                for match in re.finditer(PRETOK_PAT, chunk["content"]):
                    pretokens_to_tokenize.add(match.group())
                    pretok_seq.append(match.group())

        return pretokens_to_tokenize, pretok_seq

    def _replace_target(self, tup, target, replacement):
        new_tup = []
        i = 0

        while i < len(tup) :
            if i < len(tup) - 1 and tup[i] == target[0] and tup[i + 1] == target[1]:
                new_tup.append(replacement)
                i += 2
            else:
                new_tup.append(tup[i])
                i += 1

        return tuple(new_tup)

    @lru_cache(maxsize=4096)
    def _encode_pretoken(
        self,
        pretoken: str,
    ) -> tuple[int, ...]:
        tok_seq = tuple(self.inverse_vocab[bytes([byte])] for byte in pretoken.encode("utf-8"))

        while True:
            candidates = [
                (self.pair_to_merge[pair][0], pair, self.pair_to_merge[pair][1]) for pair in zip(tok_seq, tok_seq[1:]) if pair in self.pair_to_merge
            ]

            if not candidates:
                break

            _, pair, replacement = min(candidates)
            tok_seq = self._replace_target(tok_seq, pair, replacement)

        return tok_seq


    def encode(self, text: str) -> list[int]:
        pretokens_to_tokenize, pretok_seq = self._pretokenize(text)

        pretoken_to_tok_seq = {}

        for pretok in pretokens_to_tokenize:
            pretoken_to_tok_seq[pretok] = self._encode_pretoken(pretok)

        tok_seq = []
        for pretok in pretok_seq:
            tok_seq.extend(pretoken_to_tok_seq.get(pretok, [pretok]))
        return tok_seq

    def _scan_pretokens(self, text: str) -> Iterator[tuple[int, int, str | int]]:
        last_idx = 0

        if self._special_pattern is not None:
            for special_match in self._special_pattern.finditer(text):
                start, end = special_match.span()

                # Ordinary text before the special token.
                for match in PRETOK_PAT.finditer(text, last_idx, start):
                    yield (
                        match.start(),
                        match.end(),
                        match.group(),
                    )

                special_token = special_match.group()

                yield (
                    start,
                    end,
                    self.inverse_vocab[
                        special_token.encode("utf-8")
                    ],
                )

                last_idx = end

        # Everything after the final special token.
        for match in PRETOK_PAT.finditer(text, last_idx, len(text)):
            yield (
                match.start(),
                match.end(),
                match.group(),
            )


    def _pretokenize_iter(
        self,
        iterable: Iterable[str],
    ) -> Iterator[str | int]:
        buffer = ""

        for chunk in iterable:
            if not chunk:
                continue

            buffer += chunk

            safe_end = max(
                0,
                len(buffer) - self._stream_guard,
            )

            consumed = 0

            for _, end, pretoken in self._scan_pretokens(buffer):
                if end > safe_end:
                    break

                yield pretoken
                consumed = end

            if consumed:
                buffer = buffer[consumed:]

        for _, _, pretoken in self._scan_pretokens(buffer):
            yield pretoken


    def encode_iterable(
        self,
        iterable: Iterable[str],
    ) -> Iterator[int]:
        for pretoken in self._pretokenize_iter(iterable):
            if isinstance(pretoken, int):
                yield pretoken
            else:
                yield from self._encode_pretoken(pretoken)

    def decode(self, ids: list[int]) -> str:
        bytesarray = [self.vocab[id] for id in ids]
        bytestring = b"".join(bytesarray)
        return bytestring.decode("utf-8", errors="replace")
