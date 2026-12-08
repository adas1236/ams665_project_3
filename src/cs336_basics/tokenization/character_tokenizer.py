from os import PathLike
from typing import Iterable, Iterator


class CharacterTokenizer:
    def __init__(self, characters: Iterable[str]):
        self.vocab = dict(enumerate(sorted(set(characters))))
        self.inverse_vocab = {char: idx for idx, char in self.vocab.items()}

    @classmethod
    def from_files(cls, file_paths: Iterable[str | PathLike[str]]):
        characters = set()
        for file_path in file_paths:
            with open(file_path, "r", encoding="utf-8", newline="") as f:
                for line in f:
                    characters.update(line)

        if not characters:
            raise ValueError("Cannot build a character vocabulary from empty text files")

        return cls(characters)

    def encode(self, text: str) -> list[int]:
        return list(self.encode_iterable([text]))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            for char in text:
                try:
                    yield self.inverse_vocab[char]
                except KeyError as exc:
                    raise ValueError(f"Character {char!r} is not in the vocabulary") from exc

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[idx] for idx in ids)
