class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))

        # Add a special token for unknown characters.
        self.UNK_TOKEN = "<UNK>"
        chars.append(self.UNK_TOKEN)

        self.stoi = {ch: i for i, ch in enumerate(chars)}  # stoi: string to integer.
        self.itos = {i: ch for i, ch in enumerate(chars)}  # itos: integer to string.

        self.vocab_size = len(chars)

    # Encode a string of text to a list of integers.
    def encode(self, text):
        return [self.stoi.get(ch, self.stoi[self.UNK_TOKEN]) for ch in text]

    # Decode a list of integers to a string of text.
    def decode(self, tokens):
        return "".join([self.itos[t] for t in tokens])
