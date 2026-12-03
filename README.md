Version: 0.0.3

the tokenizer now tracks which chunks contain each byte pair. When BPE picks a pair to merge, it updates counts only in the affected chunks. During encoding, it caches up to 4,096 short chunks per vocabulary, so a frequent word can reuse its token IDs.
