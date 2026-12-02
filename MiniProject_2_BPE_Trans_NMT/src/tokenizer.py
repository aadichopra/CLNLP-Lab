from collections import Counter
from typing import List, Tuple, Dict

class SubwordBPE:
    def __init__(self, target_vocab: int = 600):
        self.target_vocab = target_vocab
        self.specials = ["<pad>", "<unk>", "<sos>", "<eos>"]
        self.vocab: Dict[str, int] = {}
        self.merges: List[Tuple[Tuple[str, str], str]] = []

    def _merge_word(self, word, pair, merged):
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                out.append(merged)
                i += 2
            else:
                out.append(word[i])
                i += 1
        return tuple(out)

    def fit(self, corpus: List[str]):
        word_freq = Counter(w for line in corpus for w in line.strip().split())
        splits = {tuple(list(w) + ["</w>"]): c for w, c in word_freq.items()}
        chars = sorted({ch for word in splits for ch in word})
        tokens = self.specials + chars
        while len(tokens) < self.target_vocab:
            pairs = Counter()
            for word, freq in splits.items():
                for i in range(len(word) - 1):
                    pairs[(word[i], word[i + 1])] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merged = "".join(best)
            self.merges.append((best, merged))
            tokens.append(merged)
            splits = {self._merge_word(w, best, merged): f for w, f in splits.items()}
        self.vocab = {tok: idx for idx, tok in enumerate(tokens)}
