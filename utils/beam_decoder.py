
import torch
import torch.nn.functional as F


class BeamSearchDecoder:

    def __init__(
        self,
        tokenizer,
        beam_width=5
    ):

        self.tokenizer = tokenizer

        self.beam_width = beam_width

        self.blank_idx = 0

    def decode(self, logits):

        # logits:
        # [B, T, C]

        probs = F.log_softmax(
            logits,
            dim=2
        )

        batch_size = probs.size(0)

        decoded_texts = []

        for b in range(batch_size):

            sequence = probs[b]

            beams = [
                ("", 0.0)
            ]

            for t in range(sequence.size(0)):

                new_beams = []

                top_probs, top_idxs = torch.topk(
                    sequence[t],
                    self.beam_width
                )

                for beam_text, beam_score in beams:

                    for prob, idx in zip(top_probs, top_idxs):

                        idx = idx.item()

                        prob = prob.item()

                        # skip blank
                        if idx == self.blank_idx:

                            new_text = beam_text

                        else:

                            char = self.tokenizer.idx2char[idx]

                            # skip special tokens
                            if char.startswith("["):
                                continue

                            new_text = beam_text + char

                        new_score = beam_score + prob

                        new_beams.append(
                            (
                                new_text,
                                new_score
                            )
                        )

                # keep best beams
                new_beams = sorted(
                    new_beams,
                    key=lambda x: x[1],
                    reverse=True
                )

                beams = new_beams[:self.beam_width]

            best_text = beams[0][0]

            # remove repeated chars
            final_text = ""

            prev = ""

            for ch in best_text:

                if ch != prev:

                    final_text += ch

                prev = ch

            decoded_texts.append(
                final_text
            )

        return decoded_texts

