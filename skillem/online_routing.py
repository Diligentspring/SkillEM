"""Fit a conservative top-1 routing rule from paired SearchQA rollouts."""
from __future__ import annotations

from math import comb


def permits(rule, score, margin):
    return rule['enabled'] and score >= rule['score'] and margin >= rule['margin']


def paired_effect(rows, use=lambda row: True):
    """Pass@k uses one paired outcome per question, including unchanged routes."""
    wins = losses = coverage = failures = draws = successes = before_pass = before_correct = 0
    for row in rows:
        before, after = row['before'], row['after']
        draws += row['draws']
        before_pass += before > 0
        before_correct += before
        if not use(row):
            continue
        coverage += 1
        successes += after - before
        wins += before == 0 and after > 0
        losses += before > 0 and after == 0
        failures += row['failures']
    discordant = wins + losses
    p_value = sum(comb(discordant, i) for i in range(wins, discordant + 1)) / 2**discordant
    count = len(rows)
    return {'count': count, 'coverage': coverage, 'wins': wins, 'losses': losses,
            'before_pass': before_pass / count if count else None,
            'after_pass': (before_pass + wins - losses) / count if count else None,
            'before_em': before_correct / draws if draws else None,
            'after_em': (before_correct + successes) / draws if draws else None,
            'pass_gain': (wins - losses) / count if count else 0.,
            'em_gain': successes / draws if draws else 0.,
            'p_value': p_value, 'resource_failures': failures}


def supports_change(effect, *, min_gain, alpha):
    return (effect['pass_gain'] >= min_gain and effect['wins'] > effect['losses']
            and effect['em_gain'] >= 0 and effect['p_value'] <= alpha
            and effect['resource_failures'] == 0)


def select_gate(fit, confirm, *, min_gain, alpha):
    disabled = {'enabled': False, 'score': -1., 'margin': 0.}
    points = [row for row in fit if row['entry'] is not None]
    scores, margins = sorted(r['score'] for r in points), sorted(r['margin'] for r in points)
    candidates = [disabled]
    if points:
        score_cuts = {-1., *(scores[int((len(points)-1)*p)] for p in (.25, .5, .75))}
        margin_cuts = {0., margins[(len(points)-1)//2]}
        candidates += [{'enabled': True, 'score': score, 'margin': margin}
                       for score in sorted(score_cuts) for margin in sorted(margin_cuts)]

    def effect(rows, rule):
        return paired_effect(rows, lambda r: r['entry'] is not None and permits(rule, r['score'], r['margin']))

    trials = [(rule, effect(fit, rule)) for rule in candidates]
    viable = [(rule, result) for rule, result in trials if result['em_gain'] >= 0 and not result['resource_failures']]
    proposed, fit_effect = max(viable, key=lambda item: (item[1]['pass_gain'], item[1]['em_gain'],
                                                          -item[1]['coverage']))
    check = effect(confirm, proposed)
    accepted = proposed['enabled'] and supports_change(check, min_gain=min_gain, alpha=alpha)
    return {'rule': proposed if accepted else disabled, 'proposed': proposed, 'accepted': accepted,
            'fit': fit_effect, 'confirmation': check, 'fit_trials': trials}
