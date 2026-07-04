import torch
import torch.nn.functional as F

from collections import defaultdict

from wordfreq import zipf_frequency


class CTCGreedyDecoder:

    def __init__(
        self,
        tokenizer,
        beam_width=10
    ):

        self.tokenizer = tokenizer

        self.blank_idx = 0

        self.beam_width = beam_width

    # =====================================================
    # BEAM SEARCH
    # Returns ALL surviving beams (up to beam_width), not
    # just the best one. Existing callers that only use
    # beams[0] behave exactly as before — this is additive.
    # =====================================================
    def beam_search_decode(
        self,
        prob_seq
    ):

        beams = [
            ([], 0.0)
        ]

        for timestep in prob_seq:

            new_beams = []

            top_probs, top_idxs = torch.topk(
                timestep,
                self.beam_width
            )

            for prefix, score in beams:

                for prob, idx in zip(
                    top_probs,
                    top_idxs
                ):

                    idx = idx.item()

                    prob = torch.log(
                        prob + 1e-8
                    ).item()

                    if idx == self.blank_idx:

                        new_prefix = prefix.copy()

                    else:

                        if (
                            len(prefix) > 0
                            and
                            prefix[-1] == idx
                        ):

                            new_prefix = prefix.copy()

                        else:

                            new_prefix = (
                                prefix + [idx]
                            )

                    new_score = (
                        score + prob
                    )

                    new_beams.append(
                        (
                            new_prefix,
                            new_score
                        )
                    )

            beam_dict = defaultdict(
                lambda: -999999
            )

            for prefix, score in new_beams:

                beam_dict[
                    tuple(prefix)
                ] = max(
                    beam_dict[
                        tuple(prefix)
                    ],
                    score
                )

            beams = sorted(
                beam_dict.items(),
                key=lambda x: x[1],
                reverse=True
            )

            beams = [
                (list(k), v)
                for k, v in beams[
                    :self.beam_width
                ]
            ]

        # Return ALL beams now, not just beams[0]
        return beams

    # =====================================================
    # MAIN DECODE (UNCHANGED BEHAVIOR)
    # Uses only the top beam, exactly as before.
    # =====================================================
    def decode(self, logits):

        probs = F.softmax(
            logits,
            dim=2
        )

        decoded_texts = []

        confidence_scores = []

        for prob_seq in probs:

            beams = self.beam_search_decode(
                prob_seq
            )

            tokens, beam_score = beams[0]

            text = self.tokenizer.decode(
                tokens
            )

            confidence = torch.exp(
                torch.tensor(
                    beam_score / (
                        len(tokens) + 1
                    )
                )
            ).item()

            decoded_texts.append(text)

            confidence_scores.append(
                confidence
            )

        return (
            decoded_texts,
            confidence_scores
        )

    # =====================================================
    # NEW: DECODE WITH WORD-FREQUENCY RESCORING
    # Inference-only, no retraining. Takes the top-N beam
    # candidates and rescores each by:
    #     final_score = ctc_score + lambda_weight * log(word_freq)
    # word_freq uses zipf_frequency (higher = more common word).
    # Words not in the frequency dictionary get a small
    # penalty rather than being discarded outright, since
    # GNHK includes many non-dictionary tokens (numbers,
    # names, %sc%/%na%/%math% placeholders, punctuation-only
    # words) that should not be unfairly punished.
    # =====================================================
    def decode_rescored(
        self,
        logits,
        lambda_weight=0.3,
        top_n=5
    ):

        probs = F.softmax(
            logits,
            dim=2
        )

        decoded_texts = []

        confidence_scores = []

        for prob_seq in probs:

            beams = self.beam_search_decode(
                prob_seq
            )

            candidates = beams[:top_n]

            best_text = None

            best_final_score = float("-inf")

            best_ctc_score = None

            best_tokens = None

            for tokens, ctc_score in candidates:

                text = self.tokenizer.decode(tokens)

                text_clean = text.strip().lower()

                # ---------------------------------------
                # WORD FREQUENCY LOOKUP
                # zipf_frequency returns 0.0 for unknown
                # words. Use a small floor instead of 0
                # so non-dictionary tokens (numbers, names,
                # placeholders) aren't catastrophically
                # penalized relative to real words.
                # ---------------------------------------
                if text_clean == "":

                    freq = 0.0

                else:

                    freq = zipf_frequency(
                        text_clean,
                        "en"
                    )

                    if freq == 0.0:

                        freq = 0.5  # small floor, not zero

                import math

                lm_score = math.log(
                    freq + 1e-3
                )

                final_score = (
                    ctc_score
                    +
                    lambda_weight * lm_score
                )

                if final_score > best_final_score:

                    best_final_score = final_score

                    best_text = text

                    best_ctc_score = ctc_score

                    best_tokens = tokens

            confidence = torch.exp(
                torch.tensor(
                    best_ctc_score / (
                        len(best_tokens) + 1
                    )
                )
            ).item()

            decoded_texts.append(best_text)

            confidence_scores.append(
                confidence
            )

        return (
            decoded_texts,
            confidence_scores
        )
# 82 import torch
# import torch.nn.functional as F

# from collections import defaultdict


# class CTCGreedyDecoder:

#     def __init__(
#         self,
#         tokenizer,
#         beam_width=10
#     ):

#         self.tokenizer = tokenizer

#         self.blank_idx = 0

#         self.beam_width = beam_width

#     # =====================================================
#     # BEAM SEARCH
#     # =====================================================
#     def beam_search_decode(
#         self,
#         prob_seq
#     ):

#         beams = [
#             ([], 0.0)
#         ]

#         for timestep in prob_seq:

#             new_beams = []

#             top_probs, top_idxs = torch.topk(
#                 timestep,
#                 self.beam_width
#             )

#             for prefix, score in beams:

#                 for prob, idx in zip(
#                     top_probs,
#                     top_idxs
#                 ):

#                     idx = idx.item()

#                     prob = torch.log(
#                         prob + 1e-8
#                     ).item()

#                     # =====================================
#                     # BLANK
#                     # =====================================
#                     if idx == self.blank_idx:

#                         new_prefix = prefix.copy()

#                     else:

#                         # collapse repeats
#                         if (
#                             len(prefix) > 0
#                             and
#                             prefix[-1] == idx
#                         ):

#                             new_prefix = prefix.copy()

#                         else:

#                             new_prefix = (
#                                 prefix + [idx]
#                             )

#                     new_score = (
#                         score + prob
#                     )

#                     new_beams.append(
#                         (
#                             new_prefix,
#                             new_score
#                         )
#                     )

#             # =============================================
#             # MERGE DUPLICATES
#             # =============================================
#             beam_dict = defaultdict(
#                 lambda: -999999
#             )

#             for prefix, score in new_beams:

#                 beam_dict[
#                     tuple(prefix)
#                 ] = max(
#                     beam_dict[
#                         tuple(prefix)
#                     ],
#                     score
#                 )

#             # =============================================
#             # KEEP TOP BEAMS
#             # =============================================
#             beams = sorted(
#                 beam_dict.items(),
#                 key=lambda x: x[1],
#                 reverse=True
#             )

#             beams = [
#                 (list(k), v)
#                 for k, v in beams[
#                     :self.beam_width
#                 ]
#             ]

#         best_tokens = beams[0][0]

#         best_score = beams[0][1]

#         return best_tokens, best_score

#     # =====================================================
#     # MAIN DECODE
#     # =====================================================
#     def decode(self, logits):

#         probs = F.softmax(
#             logits,
#             dim=2
#         )

#         decoded_texts = []

#         confidence_scores = []

#         for prob_seq in probs:

#             # =============================================
#             # BEAM SEARCH
#             # =============================================
#             tokens, beam_score = (
#                 self.beam_search_decode(
#                     prob_seq
#                 )
#             )

#             # =============================================
#             # TEXT
#             # =============================================
#             text = self.tokenizer.decode(
#                 tokens
#             )

#             # =============================================
#             # NORMALIZED CONFIDENCE
#             # =============================================
#             confidence = torch.exp(
#                 torch.tensor(
#                     beam_score / (
#                         len(tokens) + 1
#                     )
#                 )
#             ).item()

#             decoded_texts.append(text)

#             confidence_scores.append(
#                 confidence
#             )

#         return (
#             decoded_texts,
#             confidence_scores
#         )