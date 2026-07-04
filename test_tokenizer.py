from utils.tokenizer import Tokenizer

tokenizer = Tokenizer()

text = "Session"

encoded = tokenizer.encode(text)

decoded = tokenizer.decode(encoded)

print("Original:", text)

print("Encoded:", encoded)

print("Decoded:", decoded)
