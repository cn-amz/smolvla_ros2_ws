"""Uncertainty and paired counts for independent, fixed-protocol evaluation seeds.

Intervals describe valid completed cases, conditional on no runtime error. They
do not establish scene generalization or correct informative missingness.
"""
from math import comb, sqrt
from statistics import NormalDist

VALID_OUTCOMES = frozenset({'success', 'drop', 'timeout', 'model_limit'})
ERROR_OUTCOMES = frozenset({'physics_error', 'infrastructure_error'})


def wilson_interval(successes, total):
    """Two-sided 95% Wilson interval; no estimate when there are no observations."""
    if not 0 <= successes <= total:
        raise ValueError('successes must be between zero and total')
    if total == 0:
        return None
    z = NormalDist().inv_cdf(.975)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def summarize_evaluation(rows, count, methods=('original', 'reinforced')):
    """Preserve legacy summary fields and expose uncertainty and missing pairs."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError('positive planned count required')
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= {'original', 'reinforced'}:
        raise ValueError('unique original/reinforced methods required')
    rows = list(rows)
    keys = set()
    by_seed = {}
    for row in rows:
        key = row['base_seed'], row['method']
        if key in keys:
            raise ValueError('duplicate evaluation case')
        keys.add(key)
        if row['method'] not in methods or row['outcome'] not in VALID_OUTCOMES | ERROR_OUTCOMES:
            raise ValueError('case outside evaluation methods/outcomes')
        by_seed.setdefault(row['base_seed'], {})[row['method']] = row['outcome']
    if len(by_seed) > count:
        raise ValueError('more distinct seeds than planned')
    result = {}
    for method in methods:
        attempted = [row for row in rows if row['method'] == method]
        valid = [row for row in attempted if row['outcome'] in VALID_OUTCOMES]
        success = sum(row['outcome'] == 'success' for row in valid)
        result[method] = dict(
            attempted=len(attempted), completed=len(valid), planned=count, successes=success,
            success_rate=success / len(valid) if valid else None,
            success_rate_ci95=wilson_interval(success, len(valid)),
            interval_method='wilson_95_conditional_on_valid_cases',
            success_rate_attempted=success / len(attempted) if attempted else None,
            attempted_fraction=len(attempted) / count,
            valid_completion_fraction=len(valid) / count,
            errors=len(attempted) - len(valid), remaining=count - len(attempted),
            outcomes={outcome: sum(row['outcome'] == outcome for row in attempted)
                      for outcome in sorted(VALID_OUTCOMES | ERROR_OUTCOMES)},
        )
    paired = set(methods) == {'original', 'reinforced'}
    complete = [pair for pair in by_seed.values()
                if paired and len(pair) == 2 and all(outcome in VALID_OUTCOMES for outcome in pair.values())]
    both_success = sum(all(outcome == 'success' for outcome in pair.values()) for pair in complete)
    only_original = sum(pair['original'] == 'success' and pair['reinforced'] != 'success' for pair in complete)
    only_reinforced = sum(pair['original'] != 'success' and pair['reinforced'] == 'success' for pair in complete)
    discordant = only_original + only_reinforced
    # Exact two-sided binomial test on discordant pairs (no scipy dependency).
    p_value = (min(1., 2 * sum(comb(discordant, i) for i in range(min(only_original, only_reinforced) + 1))
                   / 2 ** discordant) if discordant else 1.) if complete else None
    result['paired'] = dict(
        enabled=paired, completed=len(complete), both_success=both_success,
        only_original=only_original, only_reinforced=only_reinforced,
        both_fail=len(complete) - both_success - discordant,
        success_rate_difference=(only_reinforced - only_original) / len(complete) if complete else None,
        mcnemar_exact_p_two_sided=p_value,
        missing_valid_pairs=count - len(complete) if paired else 0,
        pairs_with_errors=sum(any(outcome in ERROR_OUTCOMES for outcome in pair.values())
                              for pair in by_seed.values()) if paired else 0,
        incomplete_attempted_pairs=sum(len(pair) < 2 for pair in by_seed.values()) if paired else 0,
        unattempted_pairs=count - len(by_seed) if paired else 0,
    )
    return result
