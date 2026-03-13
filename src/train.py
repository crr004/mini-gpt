from tokenizer import CharTokenizer
from dataset import TextDataset

text = "hello world"

tokenizer = CharTokenizer(text)

tokens = tokenizer.encode(text)

dataset = TextDataset(tokens, context_length=4)

x, y = dataset[0]

print(tokenizer.decode(x.tolist()))
print(tokenizer.decode(y.tolist()))
