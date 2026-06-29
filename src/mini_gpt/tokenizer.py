class CharTokenizer:
    """A tiny character-level tokenizer for learning language modeling basics."""

    def __init__(self, vocabulary: list[str]):
        if not vocabulary:
            raise ValueError("vocabulary must not be empty")

        self.itos = list(dict.fromkeys(vocabulary))
        self.stoi = {ch: idx for idx, ch in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("text must not be empty")

        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"unknown character: {exc.args[0]!r}") from exc

    def decode(self, ids: list[int] | tuple[int, ...]) -> str:
        chars: list[str] = []
        for idx in ids:
            if idx < 0 or idx >= self.vocab_size:
                raise ValueError(f"token id out of range: {idx}")
            chars.append(self.itos[idx])
        return "".join(chars)

