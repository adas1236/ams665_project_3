import numpy as np
import pickle
from itertools import islice
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from cs336_basics.tokenization.bpe import train_bpe
from cs336_basics.tokenization.character_tokenizer import CharacterTokenizer
from cs336_basics.tokenization.tokenizer import Tokenizer

from typing import List

def parse_args(arg_list: List[str] | None = None):
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--raw_dataset_path", required=True, type=str)
    argparser.add_argument("--tokenized_dataset_path", required=True, type=str)
    argparser.add_argument("--tokenizer_save_path", required=False, type=str, default=None)
    argparser.add_argument("--tokenizer_load_path", required=False, type=str, default=None)
    argparser.add_argument("--tokenizer_type", choices=("character", "bpe"), default="character")
    argparser.add_argument("--vocab_source_paths", nargs="+", default=[],
                           help="Additional text files to include in the character vocabulary")
    argparser.add_argument("--max_vocab_size", required=False, type=int, default=10000,
                           help="Maximum vocabulary size for BPE")
    argparser.add_argument(
        "--special_tokens",
        nargs="*",
        type=str,
        required=False,
        default=["<|endoftext|>"],
        help="Special tokens for BPE",
    )
    argparser.add_argument("--num_processes", required=False, type=int, default=4,
                           help="Number of BPE preprocessing workers")

    flags = argparser.parse_args(arg_list)
    return flags

def main(arg_list: List[str] | None = None):
    flags = parse_args(arg_list)

    if flags.tokenizer_load_path is not None:
        with open(flags.tokenizer_load_path, "rb") as f:
            print(" === Loading Tokenizer ===")
            tokenizer = pickle.load(f)
            print(" === Tokenizer Loaded ===")
    elif flags.tokenizer_type == "bpe":
        print(" === Training Tokenizer === ")
        vocab, merges = train_bpe(flags.raw_dataset_path, flags.max_vocab_size, flags.special_tokens, flags.num_processes)
        print(" === Tokenizer Trained === ")

        tokenizer = Tokenizer(vocab, merges, flags.special_tokens)
    else:
        print(" === Building Character Vocabulary === ")
        tokenizer = CharacterTokenizer.from_files([flags.raw_dataset_path, *flags.vocab_source_paths])

    if len(tokenizer.vocab) > np.iinfo(np.uint16).max + 1:
        raise ValueError("Vocabulary is too large for uint16 token IDs")
    print(f"Vocabulary size: {len(tokenizer.vocab)}")

    print(" === Tokenizing Text === ")

    output_path = Path(flags.tokenized_dataset_path)
    newline = "" if isinstance(tokenizer, CharacterTokenizer) else None
    output_file = NamedTemporaryFile(mode="wb", dir=output_path.parent, delete=False)
    temp_path = Path(output_file.name)
    try:
        with output_file, open(flags.raw_dataset_path, "r", encoding="utf-8", newline=newline) as input_file:
            encoding_iterator = tokenizer.encode_iterable(input_file)

            while True:
                chunk = np.fromiter(islice(encoding_iterator, 1_000_000), dtype=np.uint16)
                if chunk.size == 0:
                    break
                chunk.tofile(output_file)

        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)

    if flags.tokenizer_save_path is not None:
        with open(flags.tokenizer_save_path, "wb") as f:
            pickle.dump(tokenizer, f)

if __name__ == '__main__':
    main()
