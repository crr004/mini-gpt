import torch


class TextDataset:

    def __init__(self, tokens, context_length):

        self.tokens = tokens
        self.context_length = context_length

    # The length of the dataset is the number of possible input-target pairs we can create.
    def __len__(self):
        return len(self.tokens) - self.context_length

    # Get a single input-target pair from the dataset.
    def __getitem__(self, idx):
        x = self.tokens[idx : idx + self.context_length]
        y = self.tokens[idx + 1 : idx + self.context_length + 1]

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
