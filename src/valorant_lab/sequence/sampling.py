"""Explicit train-only repetition of whole trajectories, never of loose frames."""
from fractions import Fraction


def validate_repeats(repeats):
    if repeats is None:
        return
    if not isinstance(repeats, dict) or not repeats:
        raise ValueError("Trajectory repeats must be a nonempty episode-to-count mapping")
    for episode, count in repeats.items():
        if (not isinstance(episode, str) or not episode.startswith("episode-")
                or any(x in episode for x in ("/", "\\", ".."))
                or type(count) is not int or not 1 <= count <= 4):
            raise ValueError("Trajectory repetition requires safe episode IDs and integer counts1..4")


def episode_order(dataset, repeats):
    """Spread repetitions over one epoch; default keeps the original exact order.

    Counts alter sampling only. Every visit starts at frame0, including any
    nonexpert prefix; chunk alignment, labels and the source manifest stay intact.
    Rational ordering avoids platform-dependent rounding and consumes no RNG.
    """
    validate_repeats(repeats)
    if repeats is None:
        return None
    episodes = dataset.episodes
    ids = [e["id"] for e in episodes]
    if (not episodes or len(set(ids)) != len(ids)
            or any(e["split"] != "train" for e in episodes)
            or not set(repeats).issubset(ids)):
        raise ValueError("Trajectory repeats may name unique approved train episodes only")
    counts = [repeats.get(name, 1) for name in ids]
    if all(count == 1 for count in counts):
        return None
    size = len(episodes)
    visits = [(Fraction(visit * size + index, count * size), index, visit)
              for index, count in enumerate(counts) for visit in range(count)]
    return [index for _, index, _ in sorted(visits)]
