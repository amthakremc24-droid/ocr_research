import torch

from utils.charset import (
char2idx,
idx2char,
PAD_TOKEN,
UNK_TOKEN
)

class Tokenizer:

    
    def __init__(self):

        self.char2idx = char2idx
        self.idx2char = idx2char

        self.pad_idx = self.char2idx[PAD_TOKEN]
        self.unk_idx = self.char2idx[UNK_TOKEN]

    def encode(self, text):

        tokens = []

        for ch in text:

            if ch in self.char2idx:
                tokens.append(self.char2idx[ch])

            else:
                tokens.append(self.unk_idx)

        return tokens

    def decode(self, tokens):

        chars = []

        for t in tokens:

            if t in self.idx2char:

                ch = self.idx2char[t]

                if ch.startswith('['):
                    continue

                chars.append(ch)

        return ''.join(chars)

    def batch_encode(self, texts):

        encoded = []

        lengths = []

        for t in texts:

            e = self.encode(t)

            encoded.extend(e)

            lengths.append(len(e))

        encoded = torch.LongTensor(encoded)

        lengths = torch.LongTensor(lengths)

        return encoded, lengths
