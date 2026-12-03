"""Sparse counting and conditional probabilities shared by Bigram and Trigram."""

from collections import Counter, defaultdict
from itertools import islice
from math import fsum

from ngram_lm.model_support import DEFAULT_ALPHA, read_model_json, validate_configuration, write_model_json
from ngram_lm.preprocessing import BOS_ID, EOS_ID, UNK_ID, encode_words, prediction_events


class SparseConditionalModel:
    """Store a Counter of observed successors for each observed history."""

    order: int
    ngram_name: str

    def __init__(self, token_to_id, alpha=DEFAULT_ALPHA):
        self._id_to_token, self._alpha = validate_configuration(token_to_id, alpha)
        self._token_to_id = dict(token_to_id)
        self._prediction_ids = tuple(token_id for token_id in range(len(token_to_id)) if token_id != BOS_ID)
        self._successors = {}
        self._context_counts = Counter()
        self._total_count = 0

    @property
    def alpha(self):
        return self._alpha

    @property
    def total_count(self):
        return self._total_count

    @property
    def prediction_vocabulary_size(self):
        return len(self._prediction_ids)

    @property
    def unique_ngram_count(self):
        return sum(map(len, self._successors.values()))

    @property
    def observed_contexts(self):
        return tuple(self._context_tokens(context) for context in sorted(self._context_counts))

    def _context_tokens(self, context_ids):
        return tuple(self._id_to_token[token_id] for token_id in context_ids)

    def _context_ids(self, context):
        if not isinstance(context, (tuple, list)) or len(context) != self.order - 1:
            raise ValueError(f"Expected a context with {self.order - 1} tokens")
        return tuple(self._token_to_id.get(token, UNK_ID) for token in context)

    def _set_counts(self, successors):
        self._successors = dict(successors)
        self._context_counts = Counter({context: row.total() for context, row in successors.items()})
        self._total_count = self._context_counts.total()

    def fit(self, sentences):
        """Count context-target pairs within each sentence."""
        successors = defaultdict(Counter)
        for words in sentences:
            word_ids = encode_words(words, self._token_to_id)
            for context_ids, target_id in prediction_events(word_ids, order=self.order):
                successors[context_ids][target_id] += 1
        if not successors:
            raise ValueError("Provide at least one training sentence")
        self._set_counts(successors)
        return self

    def context_count(self, context):
        """Return the number of observed targets following a context."""
        return self._context_counts[self._context_ids(context)]

    def count(self, context, token):
        """Return the observed count of a context-target pair."""
        context_ids = self._context_ids(context)
        token_id = self._token_to_id.get(token, UNK_ID)
        return self._successors.get(context_ids, {}).get(token_id, 0)

    def _condition(self, context, smoothed):
        if self.total_count == 0:
            raise ValueError("Fit the model before computing probabilities")
        context_ids = self._context_ids(context)
        added = self.alpha if smoothed else 0.0
        denominator = self._context_counts[context_ids] + added * self.prediction_vocabulary_size
        if denominator == 0:
            raise ValueError("Unsmoothed probabilities are undefined for an unseen context")
        return self._successors.get(context_ids, {}), added, denominator

    def probability(self, token, context, *, smoothed=True):
        """Return P(token | context), mapping unknown tokens and contexts to UNK."""
        row, added, denominator = self._condition(context, smoothed)
        token_id = self._token_to_id.get(token, UNK_ID)
        if token_id == BOS_ID:
            return 0.0
        return (row.get(token_id, 0) + added) / denominator

    def distribution(self, context, *, smoothed=True):
        """Return the prediction distribution for one context only."""
        row, added, denominator = self._condition(context, smoothed)
        return {
            self._id_to_token[token_id]: (row.get(token_id, 0) + added) / denominator
            for token_id in self._prediction_ids
        }

    def probability_mass(self, context, *, smoothed=True):
        """Sum observed probabilities and the shared mass of unobserved targets."""
        row, added, denominator = self._condition(context, smoothed)
        observed_mass = fsum((count + added) / denominator for count in row.values())
        unobserved_count = self.prediction_vocabulary_size - len(row)
        return fsum((observed_mass, unobserved_count * (added / denominator)))

    def max_normalization_error(self):
        """Return the maximum deviation from one over all observed contexts."""
        contexts = self.observed_contexts
        return {
            mode: max(abs(self.probability_mass(context, smoothed=smoothed) - 1.0) for context in contexts)
            for mode, smoothed in (("unsmoothed", False), ("smoothed", True))
        }

    def top_k(self, context, k, *, smoothed=True):
        """Rank observed successors by count, then fill any remaining places by ID."""
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        row, added, denominator = self._condition(context, smoothed)
        k = min(k, self.prediction_vocabulary_size)
        ranked = sorted(row, key=lambda token_id: (-row[token_id], token_id))[:k]
        if len(ranked) < k:
            unobserved = (token_id for token_id in self._prediction_ids if token_id not in row)
            ranked.extend(islice(unobserved, k - len(ranked)))
        return [
            (self._id_to_token[token_id], (row.get(token_id, 0) + added) / denominator)
            for token_id in ranked
        ]

    def save(self, path):
        """Save the vocabulary and sorted observed n-gram counts as JSON."""
        if self.total_count == 0:
            raise ValueError("Fit the model before saving")
        data = {
            "format_version": 1,
            "alpha": self.alpha,
            "id_to_token": self._id_to_token,
            f"{self.ngram_name}s": [
                (*context_ids, token_id, count)
                for context_ids, row in sorted(self._successors.items())
                for token_id, count in sorted(row.items())
            ],
        }
        write_model_json(path, data, compact=True)

    @classmethod
    def load(cls, path):
        """Restore sparse counts and derive context totals from them."""
        data, token_to_id = read_model_json(path)
        model = cls(token_to_id, data.get("alpha"))
        rows = data.get(f"{cls.ngram_name}s")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Model must store observed {cls.ngram_name}s")
        successors = defaultdict(Counter)
        for row in rows:
            if not isinstance(row, list) or len(row) != cls.order + 1 or any(type(n) is not int for n in row):
                raise ValueError("Each row must store its context IDs, target ID, and count")
            context = tuple(row[:-2])
            token_id, count = row[-2:]
            leading_bos = context.count(BOS_ID)
            if (
                any(not 0 <= item < len(token_to_id) for item in row[:-1])
                or EOS_ID in context
                or BOS_ID in context[leading_bos:]
                or token_id == BOS_ID
                or count <= 0
                or token_id in successors[context]
            ):
                raise ValueError(f"Invalid or repeated {cls.ngram_name}")
            successors[context][token_id] = count
        model._set_counts(successors)
        return model
