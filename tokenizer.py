"""A small byte-level BPE tokenizer for learning. Run with Python 3.9+."""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile


# Byte values use IDs 0..255. Only the chat formatter inserts control IDs.
PAD, BOS, USER, ASSISTANT, EOS = range(256, 261)
FIRST_MERGE = 261
ROLE_IDS = {"user": USER, "assistant": ASSISTANT}
# Keep all whitespace. A merge can never cross a whitespace boundary.
CHUNKS = re.compile(r"\s+|\S+")


def character_group(char):
    category = unicodedata.category(char)
    if category[0] in ("L", "M") or char in ("\u200c", "\u200d"):
        return "word"
    if category == "Nd":
        return "digits"
    if char.isspace():
        return "whitespace"
    return "symbols"


def split_chunks(text, mode):
    """Return exact slices of the input. Digits use groups of up to three."""
    if mode == "whitespace":
        yield from CHUNKS.findall(text)
        return
    if mode != "unicode":
        raise ValueError("mode must be 'unicode' or 'whitespace'")
    for group, chars in groupby(text, character_group):
        chunk = "".join(chars)
        if group == "digits":
            for i in range(0, len(chunk), 3):
                yield chunk[i:i + 3]
        else:
            yield chunk


def merge_pair(ids, pair, new_id):
    """Replace non-overlapping occurrences, scanning from left to right."""
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class ChatTokenizer:
    def __init__(self, merges=(), *, mode="whitespace"):
        if mode not in ("whitespace", "unicode"):
            raise ValueError("Unknown pre-tokenization mode")
        self.mode = mode
        self.merge_ids = {}
        self.pieces = {i: bytes([i]) for i in range(256)}
        # Keep cached results private to this vocabulary. Tuples cannot be
        # changed by callers that modify the list returned by encode().
        self._cached_chunk = lru_cache(maxsize=4096)(self._encode_chunk)
        for pair in merges:
            self._add_merge(pair)

    @property
    def vocab_size(self):
        return FIRST_MERGE + len(self.merge_ids)

    def _add_merge(self, pair):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(token) is not int for token in pair)):
            raise ValueError(f"Expected two integer token IDs, got {pair!r}")
        pair = tuple(pair)
        left, right = pair
        if pair in self.merge_ids or left not in self.pieces or right not in self.pieces:
            raise ValueError(f"Invalid merge: {pair}")
        new_id = self.vocab_size
        self.pieces[new_id] = self.pieces[left] + self.pieces[right]
        self.merge_ids[pair] = new_id
        self._cached_chunk.cache_clear()
        return new_id

    @classmethod
    def train(cls, texts, max_merges=100, *, mode="whitespace", min_frequency=2):
        """Learn on training text only. Ties go to the smallest ID pair."""
        if max_merges < 0:
            raise ValueError("max_merges must be nonnegative")
        if min_frequency < 1:
            raise ValueError("min_frequency must be positive")
        tokenizer = cls(mode=mode)
        chunks = Counter(tuple(s.encode("utf-8")) for text in texts
                         for s in split_chunks(text, mode))
        # Distinct source chunks stay distinct: decoding the merged IDs always
        # recovers their original bytes, so their training weights stay fixed.
        words = list(chunks)
        weights = list(chunks.values())
        counts = Counter()
        locations = defaultdict(set)

        def index_pairs(word_id, add):
            weight = weights[word_id]
            word = words[word_id]
            local_counts = Counter(zip(word, word[1:]))
            for pair, frequency in local_counts.items():
                total = frequency * weight
                if add:
                    counts[pair] += total
                    locations[pair].add(word_id)
                else:
                    counts[pair] -= total
                    locations[pair].remove(word_id)
                    if not counts[pair]:
                        del counts[pair]
                        del locations[pair]

        for word_id in range(len(words)):
            index_pairs(word_id, add=True)
        for _ in range(max_merges):
            if not counts:
                break
            best = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[best] < min_frequency:
                break
            new_id = tokenizer._add_merge(best)
            for word_id in tuple(locations[best]):
                index_pairs(word_id, add=False)
                words[word_id] = merge_pair(words[word_id], best, new_id)
                index_pairs(word_id, add=True)
        return tokenizer

    def _encode_chunk(self, chunk):
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pairs = zip(ids, ids[1:])
            known = (pair for pair in pairs if pair in self.merge_ids)
            best = min(known, key=self.merge_ids.get, default=None)
            if best is None:
                break
            ids = merge_pair(ids, best, self.merge_ids[best])
        return tuple(ids)

    def encode(self, text):
        """Encode message content without adding control tokens."""
        if not self.merge_ids:
            return list(text.encode("utf-8"))
        result = []
        for chunk in split_chunks(text, self.mode):
            # Long one-off strings should not displace common words in the cache.
            if len(chunk) <= 128:
                result.extend(self._cached_chunk(chunk))
            else:
                result.extend(self._encode_chunk(chunk))
        return result

    def decode(self, ids, errors="strict"):
        """Decode content IDs. Use errors='replace' for incomplete generated bytes."""
        data = bytearray()
        for token_id in ids:
            if token_id not in self.pieces:
                raise ValueError(f"Expected a content token ID, got {token_id}")
            data.extend(self.pieces[token_id])
        return data.decode("utf-8", errors=errors)

    def format_chat(self, messages, generation_prompt=False):
        """Pass (role, text) pairs. EOS ends each completed message."""
        ids = [BOS]
        for role, content in messages:
            ids.append(ROLE_IDS[role])
            ids.extend(self.encode(content))
            ids.append(EOS)
        if generation_prompt:
            ids.append(ASSISTANT)
        return ids

    def save(self, path):
        destination = Path(path)
        model = {"version": 2, "mode": self.mode, "merges": list(self.merge_ids)}
        temp_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8",
                                    dir=destination.parent, delete=False) as temp:
                temp_path = Path(temp.name)
                json.dump(model, temp)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp_path, destination)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or type(saved.get("version")) is not int:
            raise ValueError("Tokenizer file must contain an integer version")
        if saved["version"] not in (1, 2):
            raise ValueError("Unsupported tokenizer version")
        if not isinstance(saved.get("merges"), list):
            raise ValueError("Tokenizer file must contain an ordered list of merges")
        mode = "whitespace" if saved["version"] == 1 else saved.get("mode")
        return cls(saved["merges"], mode=mode)


def evaluate(tokenizer, texts):
    """Aggregate content tokens only and verify exact reconstruction."""
    byte_count = token_count = 0
    for text in texts:
        ids = tokenizer.encode(text)
        if tokenizer.decode(ids) != text:
            raise ValueError("Round trip failed")
        byte_count += len(text.encode("utf-8"))
        token_count += len(ids)
    return {"tokens": token_count, "bytes": byte_count, "vocab_size": tokenizer.vocab_size,
            "bytes_per_token": round(byte_count / token_count, 3) if token_count else None}


def run_demo():
    # Learn from a repeated price, then try a price absent from training.
    train_texts = ["চা২৫০", "চা২৫০", "tea250", "tea250"]
    seen = "চা২৫০"
    held_out = ["tea990", "চা৯৯!"]
    for mode in ("whitespace", "unicode"):
        tok = ChatTokenizer.train(train_texts, mode=mode)
        print(mode)
        for text in [seen, *held_out]:
            print(" ", text, list(split_chunks(text, mode)), tok.encode(text))
        print("  Held-out:", evaluate(tok, held_out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="UTF-8 training file, one example per line")
    parser.add_argument("--eval", type=Path, help="Separate UTF-8 validation file")
    parser.add_argument("--mode", choices=["unicode", "whitespace"], default="unicode")
    parser.add_argument("--max-merges", type=int, default=100)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--save", type=Path, help="Output tokenizer JSON")
    args = parser.parse_args()
    if args.train is None:
        if args.eval or args.save:
            parser.error("--eval and --save require --train")
        run_demo()
        return
    if args.eval and args.eval.resolve() == args.train.resolve():
        parser.error("Use separate files for training and evaluation")
    # Line endings are part of the input, including CRLF on Windows.
    with args.train.open(encoding="utf-8", newline="") as training:
        tok = ChatTokenizer.train(training, args.max_merges, mode=args.mode,
                                  min_frequency=args.min_frequency)
    print("Vocabulary size:", tok.vocab_size)
    if args.eval:
        with args.eval.open(encoding="utf-8", newline="") as validation:
            print("Held-out:", evaluate(tok, validation))
    if args.save:
        tok.save(args.save)


if __name__ == "__main__":
    main()
