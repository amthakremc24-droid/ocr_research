from wordfreq import zipf_frequency

from utils.word_dictionary import COMMON_WORDS
from utils.language_refiner import (
    levenshtein_distance
)


class SafeRefiner:

    def __init__(self):

        self.dictionary = COMMON_WORDS

    # =====================================================
    # BEST CANDIDATE
    # =====================================================
    def find_best_candidate(self, word):

        best_word = word

        best_distance = 999

        for candidate in self.dictionary:

            dist = levenshtein_distance(
                word.lower(),
                candidate.lower()
            )

            # keep closest
            if dist < best_distance:

                best_distance = dist

                best_word = candidate

        return best_word, best_distance

    # =====================================================
    # SAFE CORRECTION
    # =====================================================
    def refine_word(
        self,
        word,
        confidence
    ):

        clean_word = (
            word.replace(".", "")
                .replace(",", "")
                .replace(":", "")
                .replace(";", "")
                .replace("?", "")
                .replace("!", "")
        )

        # -------------------------------------------------
        # SHORT WORDS
        # -------------------------------------------------
        if len(clean_word) <= 2:

            return word

        # -------------------------------------------------
        # NON ALPHABETIC
        # -------------------------------------------------
        if not clean_word.isalpha():

            return word

        # -------------------------------------------------
        # HIGH CONFIDENCE
        # -------------------------------------------------
        if confidence >= 0.75:

            return word

        # -------------------------------------------------
        # CURRENT WORD SCORE
        # -------------------------------------------------
        current_score = zipf_frequency(
            clean_word.lower(),
            "en"
        )

        # -------------------------------------------------
        # ALREADY COMMON WORD
        # -------------------------------------------------
        if current_score >= 3.5:

            return word

        # -------------------------------------------------
        # BEST CANDIDATE
        # -------------------------------------------------
        best_word, best_distance = (
            self.find_best_candidate(
                clean_word
            )
        )

        # -------------------------------------------------
        # CANDIDATE SCORE
        # -------------------------------------------------
        candidate_score = zipf_frequency(
            best_word.lower(),
            "en"
        )

        # -------------------------------------------------
        # SAFE RULES
        # -------------------------------------------------
        if (
            best_distance <= 1
            and
            candidate_score > current_score
            and
            candidate_score >= 3.5
        ):

            # preserve punctuation
            if word.endswith("."):

                return best_word + "."

            return best_word

        return word

    # =====================================================
    # SENTENCE
    # =====================================================
    def refine_sentence(
        self,
        words,
        confidences
    ):

        refined = []

        for word, conf in zip(
            words,
            confidences
        ):

            refined_word = self.refine_word(
                word,
                conf
            )

            refined.append(refined_word)

        return refined