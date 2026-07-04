# utils/charset.py

import string

# Character set
CHARSET = (
    string.digits +
    string.ascii_letters +
    string.punctuation +
    " "
)

# Remove duplicates
CHARSET = ''.join(dict.fromkeys(CHARSET))

# Special tokens
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
SOS_TOKEN = "[SOS]"
EOS_TOKEN = "[EOS]"

TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN
]

# Final vocabulary
VOCAB = TOKENS + list(CHARSET)

# Mappings
char2idx = {c: i for i, c in enumerate(VOCAB)}
idx2char = {i: c for i, c in enumerate(VOCAB)}

VOCAB_SIZE = len(VOCAB)

print("Vocabulary size:", VOCAB_SIZE)