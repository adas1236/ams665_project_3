import os, sys
from typing import BinaryIO
import regex as re
from collections import Counter
import multiprocessing

PRETOK_PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def replace_target(tup, target, replacement):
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

def pretokenize(input_path, start_bound, end_bound, special_tokens):
    with open(input_path, 'rb') as f:
        f.seek(start_bound)
        bytes_to_read = end_bound - start_bound
        byte_chunk = f.read(bytes_to_read)
        full_text = byte_chunk.decode('utf-8', errors='ignore')

    if special_tokens:
        special_pattern = "|".join(
            re.escape(token)
            for token in sorted(special_tokens, key=len, reverse=True)
        )
        text_chunks = re.split(special_pattern, full_text)
    else:
        text_chunks = [full_text]

    pretok_iter = (
        tuple(byte + len(special_tokens) for byte in match.group().encode("utf-8"))
        for chunk in text_chunks
        for match in re.finditer(PRETOK_PAT, chunk)
    )

    return Counter(pretok_iter)

def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
        num_processes: int = 4
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    assert vocab_size >= 256 + len(special_tokens), "vocab too small to contain special tokens and bytestrings"
    
    vocab = {}

    for i, token in enumerate(special_tokens):
        vocab[i] = token.encode("utf-8")

    for i in range(256):
        vocab[i + len(special_tokens)] = bytes([i])

    with open(input_path, 'br') as f:
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    with multiprocessing.Pool(num_processes) as pool:
        partial_counts = pool.starmap(
            pretokenize, [(input_path, start_bound, end_bound, special_tokens) for start_bound, end_bound in zip(boundaries, boundaries[1:])]
        )

    pretok_counts = Counter()
    for counts in partial_counts:
        pretok_counts.update(counts)
    
    merges = []

    pair_to_words = {}
    pair_counts = {}

    for key in pretok_counts.keys():
        if len(key) > 1:
            for i in range(len(key) - 1):
                pair = (key[i], key[i + 1])
                pair_to_words.setdefault(pair, set()).add(key)
                pair_counts[pair] = pair_counts.get(pair, 0) + pretok_counts[key]


    while len(vocab) < vocab_size and pair_counts:
        best_pair = max(pair_counts, key=lambda k: (pair_counts[k], vocab[k[0]], vocab[k[1]]))

        words = pair_to_words.pop(best_pair)
        for word in words:
            if len(word) > 1:
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) - pretok_counts[word]

                    if pair != best_pair:
                        pair_to_words[pair].discard(word)

        vocab[len(vocab)] = vocab[best_pair[0]] + vocab[best_pair[1]]
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))
        
        for word in words:
            new_word = replace_target(word, best_pair, len(vocab) - 1)
            pretok_counts[new_word] = pretok_counts.pop(word)

            if len(new_word) > 1:
                for i in range(len(new_word) - 1):
                    new_pair = (new_word[i], new_word[i + 1])
                    pair_counts[new_pair] = pair_counts.get(new_pair, 0) + pretok_counts[new_word]
                    pair_to_words.setdefault(new_pair, set()).add(new_word)

        pair_counts = {k: v for k, v in pair_counts.items() if v >= 1}

    return vocab, merges