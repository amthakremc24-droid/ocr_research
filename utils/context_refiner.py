from wordfreq import zipf_frequency

from utils.word_dictionary import COMMON_WORDS
from utils.language_refiner import (
    levenshtein_distance
)


class ContextRefiner:

    def __init__(self):

        self.dictionary = COMMON_WORDS

    # =================================================
    # FIND BEST CANDIDATE
    # =================================================
    def find_best_candidate(self, word):

        best_word = word

        best_distance = 999

        for candidate in self.dictionary:

            dist = levenshtein_distance(
                word.lower(),
                candidate.lower()
            )

            if dist < best_distance:

                best_distance = dist

                best_word = candidate

        return best_word, best_distance

    # =================================================
    # REFINE
    # =================================================
    def refine_sentence(
        self,
        words,
        confidences=None,
        confidence_threshold=0.20
    ):

        refined_words = []

        # ---------------------------------------------
        # DEFAULT CONFIDENCE
        # ---------------------------------------------
        if confidences is None:

            confidences = [
                0.0 for _ in words
            ]

        # ---------------------------------------------
        # LOOP
        # ---------------------------------------------
        for word, conf in zip(
            words,
            confidences
        ):

            clean_word = (
                word.replace(".", "")
                    .replace(",", "")
                    .replace(":", "")
                    .replace(";", "")
                    .replace("?", "")
            )

            # -----------------------------------------
            # SHORT WORDS
            # -----------------------------------------
            if len(clean_word) <= 2:

                refined_words.append(word)

                continue

            # -----------------------------------------
            # NON-ALPHABETIC
            # -----------------------------------------
            if not clean_word.isalpha():

                refined_words.append(word)

                continue

            # -----------------------------------------
            # HIGH CONFIDENCE OCR
            # -----------------------------------------
            if conf >= confidence_threshold:

                refined_words.append(word)

                continue

            # -----------------------------------------
            # WORD FREQUENCY SCORE
            # -----------------------------------------
            word_score = zipf_frequency(
                clean_word.lower(),
                "en"
            )

            # -----------------------------------------
            # KEEP COMMON WORDS
            # -----------------------------------------
            if word_score >= 4.0:

                refined_words.append(word)

                continue

            # -----------------------------------------
            # FIND BEST MATCH
            # -----------------------------------------
            best_word, best_distance = (
                self.find_best_candidate(
                    clean_word
                )
            )

            # -----------------------------------------
            # CANDIDATE SCORE
            # -----------------------------------------
            candidate_score = zipf_frequency(
                best_word.lower(),
                "en"
            )

            # -----------------------------------------
            # SAFE CORRECTION
            # -----------------------------------------
            if (
                best_distance == 1
                and
                candidate_score > word_score
            ):

                refined_words.append(
                    best_word
                )

            else:

                refined_words.append(word)

        return refined_words