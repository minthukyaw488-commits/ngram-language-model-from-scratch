"""Teacher-forced metrics for the project's count-based language models."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from math import exp, fsum, inf, isfinite, log

from ngram_lm.preprocessing import EOS_ID, encode_words, prediction_events


CONTEXT_GROUPS = (
    ("Unseen (0)", 0),
    ("Rare (1)", 1),
    ("Low (2–5)", 5),
    ("Medium (6–20)", 20),
    ("High (21+)", inf),
)


@dataclass
class EvaluationCounts:
    """Validation event counts independent of alpha, including cached-rank hits."""

    frequency_pairs: Counter = field(default_factory=Counter)
    top1_correct: int = 0
    top5_correct: int = 0
    target_sequence_sha256: str | None = None

    @property
    def targets(self):
        return self.frequency_pairs.total()

    def record(self, context_count, ngram_count, rank):
        self.frequency_pairs[context_count, ngram_count] += 1
        self.top1_correct += rank == 1
        self.top5_correct += 1 <= rank <= 5

    def metrics(self, alpha, vocabulary_size):
        """Score the count pairs with natural logs and an accurate sum."""
        targets = self.targets
        if not targets:
            raise ValueError("Evaluation requires at least one target")
        added_mass = alpha * vocabulary_size
        if alpha < 0 or not isfinite(added_mass) or vocabulary_size < 1:
            raise ValueError("Use a finite nonnegative alpha and positive vocabulary size")
        unseen_contexts = sum(n for (context, _), n in self.frequency_pairs.items() if context == 0)
        unseen_ngrams = sum(n for (_, ngram), n in self.frequency_pairs.items() if ngram == 0)
        if alpha == 0 and unseen_contexts:
            raise ValueError("Unsmoothed probabilities are undefined for an unseen context")

        if alpha == 0 and unseen_ngrams:
            total_nll = inf
        else:
            total_nll = fsum(
                occurrences * (log(context + added_mass) - log(ngram + alpha))
                for (context, ngram), occurrences in self.frequency_pairs.items()
            )
        mean_nll = total_nll / targets
        try:
            perplexity = exp(mean_nll)
        except OverflowError:
            perplexity = inf
        return {
            "targets": targets,
            "total_nll": total_nll,
            "mean_nll": mean_nll,
            "perplexity": perplexity,
            "top1_correct": self.top1_correct,
            "top1_accuracy": self.top1_correct / targets,
            "top5_correct": self.top5_correct,
            "top5_accuracy": self.top5_correct / targets,
            "unseen_contexts": unseen_contexts,
            "unseen_context_rate": unseen_contexts / targets,
            "unseen_ngrams": unseen_ngrams,
            "unseen_ngram_rate": unseen_ngrams / targets,
        }


def collect_evaluation(models, token_to_id, sentences):
    """Collect alpha-independent statistics for models keyed by n-gram order."""
    encoded = [encode_words(words, token_to_id) for words in sentences]
    if not encoded:
        raise ValueError("Evaluation requires at least one sentence")
    id_to_token = tuple(sorted(token_to_id, key=token_to_id.get))
    return {
        order: _collect_model(model, order, id_to_token, encoded)
        for order, model in models.items()
    }


def _collect_model(model, order, id_to_token, encoded):
    overall = EvaluationCounts()
    groups = {label: EvaluationCounts() for label, _ in CONTEXT_GROUPS} if order > 1 else {}
    cache = {}
    target_digest = sha256()
    for word_ids in encoded:
        reference_targets = (*word_ids, EOS_ID)
        events = prediction_events(word_ids, order)
        for (context_ids, target_id), reference_id in zip(events, reference_targets, strict=True):
            if target_id != reference_id:
                raise ValueError("Model order changed the reference target sequence")
            target_digest.update(target_id.to_bytes(4, "big"))
            if context_ids not in cache:
                context, context_count, ranking = _context_ranking(model, order, id_to_token, context_ids)
                group = next(label for label, upper in CONTEXT_GROUPS if context_count <= upper)
                cache[context_ids] = (
                    context, context_count, group,
                    {token: rank for rank, (token, _) in enumerate(ranking, 1)},
                )
            context, context_count, group, ranks = cache[context_ids]
            target = id_to_token[target_id]
            ngram_count = model.count(target) if order == 1 else model.count(context, target)
            rank = ranks.get(target, 0)
            overall.record(context_count, ngram_count, rank)
            if groups:
                groups[group].record(context_count, ngram_count, rank)
    overall.target_sequence_sha256 = target_digest.hexdigest()
    return overall, groups


def _context_ranking(model, order, id_to_token, context_ids):
    # Adding the same alpha to each candidate preserves the count ranking.
    if order == 1:
        return None, model.total_count, model.top_k(5)
    context = id_to_token[context_ids[0]] if order == 2 else tuple(
        id_to_token[token_id] for token_id in context_ids
    )
    return context, model.context_count(context), model.top_k(context, 5)
