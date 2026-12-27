"""Pregame alternatives to entering five overlapping lineup ratings directly."""
import pandas as pd

COLUMNS = ["lineup_adjustment", "lineup_replacement"]


def build(x):
    """Discount each team's ratings separately before taking home minus away.

    The overlap weights are heuristics, not probabilities. They describe
    continuity over the lineup window and stability of the last three games.
    Projected lost minutes refer to the broader roster, so replacement value
    is a sensitivity estimate, not a claim about who will receive those minutes.
    """
    def team(sign):
        # Frozen inputs store home-away differences and home+away sums.
        def value(key):
            return (x[key + "_sum"] + sign * x[key]) / 2

        stability = value("lineup_continuity") * value("rot_overlap")
        lost = (value("dynamic_lost_minutes") / 240).clip(0, 1)
        unit = value("lineup_offense") + value("lineup_defense")
        box = value("impact_offense") + value("impact_defense")
        # Bench is a per-player value. The projected rotation has five slots.
        bench_gap = 5 * value("lineup_bench") - unit
        return pd.DataFrame({
            "lineup_adjustment": stability * (1 - lost) * (unit - box),
            "lineup_replacement": stability * lost * bench_gap,
        })

    covered = x.lineup_covered.eq(1) & x.rot_covered.eq(1)
    return (team(1) - team(-1)).where(covered, 0.)
