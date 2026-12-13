"""
normalisation.py

Turns each dimension's raw score (every one on its own scale) into a common
0-100 decay score:

        0   = no more change than normal random noise
        100 = severe decay

Formula (for every dimension):

                         raw score  -  noise level
    score = 100  x  -------------------------------------    (kept between 0 and 100)
                      severe level  -  noise level

    noise level   = 95th percentile of the no-change (null) windows   (calibration.py)
    severe level  = the "severity anchor" from the config file, e.g. PSI 0.25

Safety rule: if a dimension is so noisy that its noise level comes close to the
anchor, the severe level is raised to twice the noise level, so random noise can
never produce a high score.
"""

import math

MINIMUM_ANCHOR_TO_NOISE_RATIO = 2.0


def get_effective_anchor(anchor, noise_level):
    """The severe level actually used: the config anchor, or 2 x noise if that is higher."""
    safer_anchor = noise_level * MINIMUM_ANCHOR_TO_NOISE_RATIO
    if safer_anchor > anchor:
        return safer_anchor
    return anchor


def normalise_raw_score(raw_score, noise_level, anchor):
    """Convert one raw score into a 0-100 decay score. Returns NaN if the raw score is NaN."""
    if raw_score is None or math.isnan(raw_score):
        return float("nan")

    effective_anchor = get_effective_anchor(anchor, noise_level)
    distance_above_noise = raw_score - noise_level
    full_range = effective_anchor - noise_level

    if full_range <= 0:
        return 0.0

    score = 100.0 * distance_above_noise / full_range
    if score < 0:
        score = 0.0
    if score > 100:
        score = 100.0
    return float(score)
