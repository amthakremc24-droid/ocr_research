
from utils.word_dictionary import COMMON_WORDS


# -------------------------
# LEVENSHTEIN DISTANCE
# -------------------------
def levenshtein_distance(s1, s2):

    m = len(s1)
    n = len(s2)

    dp = [[0]*(n+1) for _ in range(m+1)]

    for i in range(m+1):
        dp[i][0] = i

    for j in range(n+1):
        dp[0][j] = j

    for i in range(1, m+1):

        for j in range(1, n+1):

            if s1[i-1] == s2[j-1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )

    return dp[m][n]


# -------------------------
# SMART LANGUAGE REFINER
# -------------------------
class LanguageRefiner:

    def __init__(self):

        self.dictionary = COMMON_WORDS

    def is_valid_word(self, word):

        clean_word = word.replace(".", "") \
                         .replace(",", "") \
                         .replace(":", "") \
                         .replace(";", "") \
                         .replace("?", "")

        for candidate in self.dictionary:

            if clean_word.lower() == candidate.lower():

                return True

        return False

    def refine(self, word, confidence):

        # -------------------------
        # SHORT WORDS
        # -------------------------
        if len(word) <= 2:

            return word

        # -------------------------
        # CLEAN WORD
        # -------------------------
        clean_word = word.replace(".", "") \
                         .replace(",", "") \
                         .replace(":", "") \
                         .replace(";", "") \
                         .replace("?", "")

        # -------------------------
        # NON-ALPHABETIC
        # -------------------------
        if not clean_word.isalpha():

            return word

        # -------------------------
        # VALID WORD + HIGH CONF
        # KEEP ORIGINAL
        # -------------------------
        if self.is_valid_word(word):

            if confidence > 0.90:

                return word

        # -------------------------
        # FIND BEST MATCH
        # -------------------------
        best_word = word

        best_distance = 999

        for candidate in self.dictionary:

            dist = levenshtein_distance(
                clean_word.lower(),
                candidate.lower()
            )

            if dist < best_distance:

                best_distance = dist

                best_word = candidate

        # -------------------------
        # APPLY ONLY CLOSE MATCH
        # -------------------------
        if best_distance <= 2:

            # preserve uppercase
            if word.isupper():

                return best_word.upper()

            # preserve capitalization
            elif word[0].isupper():

                return best_word.capitalize()

            else:

                return best_word

        return word

