#!/usr/bin/env python3
"""Undervisited Radar: pick the Roblox games most likely to break out.

Usage: main.py [input.json output.json]
With no arguments it reads the single *.in file from /input and writes
the answer to /output (the layout the grader mounts).

Approach
--------
Two logistic scorers, trained offline on the kit's twelve public practice
weeks (2,325 eligible games, 68 breakouts), are averaged. Each game is
summarised by robust statistics of its fourteen daily visit counts:

* log-linear growth over 7 and 14 days, computed on winsorised counts
  (each day capped at three times the median day, so a one-day spike
  cannot fake sustained growth);
* the recent level, taken as the median of the last five days;
* how many visits the game still needs to reach 100k, versus a
  thirty-day projection from its level at capped growth;
* staying power: the share of visits that became favourites, and the
  average session length;
* age (young games break out more), launch-week interactions, and
  penalties for flat games and for spikes that already faded.

A week-level check looks at the whole platform: total daily visits in
the second half of the window against the first. If the platform is
flat or falling, the week is treated as a no-breakout week and the
answer is the empty list (worth full marks there, while any pick
scores zero). Otherwise games are ranked by the ensemble probability
and listed while it stays at or above 0.15, at most five in an
ordinary week and ten in a viral one.

The numbers below are plain fitted coefficients. The program is pure
stdlib, reads nothing but its input file, uses no randomness, and
breaks score ties by game id, so two runs always write identical bytes.
Before writing, the ranked list is checked against the answer rules
(at most 10 ids, each once, each an eligible game of the snapshot);
a list that fails the check is reported on stderr and the run exits
non-zero instead of writing a bad answer.
"""
import json
import math
import os
import sys

# Each model: feature order, coefficients, intercept, and the training
# mean / spread each feature is standardised with.
_WEIGHTS = {
    "A": {
        "fields": ("loglvl", "loglvl3", "g7", "g14", "needr", "projr",
                   "faded", "fav", "sess", "logdays", "nz", "launch",
                   "launch_fav", "launch_sess", "launch_lvl", "flatq"),
        "coef": (0.265035, 0.092347, 0.05723, 0.930487, -0.077888,
                 -0.027493, -0.1562, 0.419306, 0.130096, -0.379505,
                 0.037442, 0.105228, 0.133176, 0.220318, -0.236096,
                 -0.455549),
        "intercept": -4.362176,
        "mean": {"loglvl": 4.351115, "loglvl3": 4.568441, "g7": 0.01028,
                 "g14": 0.010836, "needr": -4.047096, "projr": -3.830636,
                 "faded": 0.083936, "fav": 0.052467, "sess": 13.879957,
                 "logdays": 3.572775, "nz": 0.852258, "launch": 0.143656,
                 "launch_fav": 0.00753, "launch_sess": 0.096067,
                 "launch_lvl": 0.506724, "flatq": 0.062041},
        "scale": {"loglvl": 1.809445, "loglvl3": 1.663157, "g7": 0.089832,
                  "g14": 0.065044, "needr": 2.841654, "projr": 3.042163,
                  "faded": 1.149922, "fav": 0.029847, "sess": 7.675152,
                  "logdays": 1.581743, "nz": 0.287697, "launch": 0.35074,
                  "launch_fav": 0.021821, "launch_sess": 0.275684,
                  "launch_lvl": 1.667452, "flatq": 0.069449},
    },
    "B": {
        "fields": ("loglvl", "loglvl3", "g7", "g14", "needr", "projr",
                   "spike", "faded", "fav", "sess", "logdays", "nz",
                   "launch", "launch_fav", "launch_sess", "launch_lvl",
                   "flatq", "flat_q", "flat_q2"),
        "coef": (0.27504, 0.002936, 0.013297, 0.935769, 0.013291, 0.047591,
                 0.305982, -0.113391, 0.440179, 0.146689, -0.347968,
                 0.081512, 0.055506, 0.146497, 0.224379, -0.164995,
                 -0.217827, -0.135444, -0.217827),
        "intercept": -4.402606,
        "mean": {"loglvl": 4.351115, "loglvl3": 4.568441, "g7": 0.01028,
                 "g14": 0.010836, "needr": -4.047096, "projr": -3.830636,
                 "spike": 0.581464, "faded": 0.083936, "fav": 0.052467,
                 "sess": 13.879957, "logdays": 3.572775, "nz": 0.852258,
                 "launch": 0.143656, "launch_fav": 0.00753,
                 "launch_sess": 0.096067, "launch_lvl": 0.506724,
                 "flatq": 0.062041, "flat_q": 0.025725, "flat_q2": 0.03102},
        "scale": {"loglvl": 1.809445, "loglvl3": 1.663157, "g7": 0.089832,
                  "g14": 0.065044, "needr": 2.841654, "projr": 3.042163,
                  "spike": 1.392586, "faded": 1.149922, "fav": 0.029847,
                  "sess": 7.675152, "logdays": 1.581743, "nz": 0.287697,
                  "launch": 0.35074, "launch_fav": 0.021821,
                  "launch_sess": 0.275684, "launch_lvl": 1.667452,
                  "flatq": 0.069449, "flat_q": 0.039131, "flat_q2": 0.034724},
    },
}

P_MIN = 0.15        # lowest ensemble probability worth listing
DRIFT_EMPTY = 1.075  # below this the week looks like a no-breakout week
DRIFT_VIRAL = 1.25   # at or above this, allow the full ten picks
CAP_NORMAL = 5
CAP_VIRAL = 10


def _mid(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _trend(days, values):
    """Slope of log(value) on day, least squares, positive values only."""
    sx = sy = sxx = sxy = 0.0
    n = 0
    for d, v in zip(days, values):
        if v <= 0:
            continue
        y = math.log(v)
        sx += d
        sy += y
        sxx += d * d
        sxy += d * y
        n += 1
    if n < 2:
        return 0.0
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0
    return (n * sxy - sx * sy) / den


def _game_vector(record):
    """Feature dictionary for one game record."""
    daily = record["daily_visits"]
    total = record["visits"]
    width = len(daily)
    ceiling = max(1.0, 3.0 * _mid(daily))
    clipped = [v if v < ceiling else ceiling for v in daily]
    level = _mid(daily[-5:])
    level3 = _mid(daily[-3:])
    growth7 = _trend(range(width - 7, width), clipped[-7:])
    growth14 = _trend(range(width), clipped)
    still_needed = (100000 - total) / 30.0
    active_days = sum(1 for v in daily if v > 0)
    old_peak = max(daily[:-3]) if width > 3 else 0
    fav_share = record["favorites"] / max(1, total)
    session = record["avg_session_min"]
    age = record["days_since_release"]
    step = max(-0.05, min(0.12, growth7))
    running = float(level)
    projected = 0.0
    for _ in range(30):
        running = min(running * (1.0 + step), level * 8)
        projected += running
    is_launch = 1.0 if age <= 5 else 0.0
    is_flat = 1.0 if level < 150 else 0.0
    return {
        "loglvl": math.log1p(level),
        "loglvl3": math.log1p(level3),
        "g7": max(-0.3, min(0.5, growth7)),
        "g14": max(-0.3, min(0.5, growth14)),
        "needr": math.log(max(1e-6, level / max(1.0, still_needed))),
        "projr": math.log(max(1e-6, projected / max(1.0, 100000 - total))),
        "spike": math.log(max(1.0, max(daily[-3:]) / max(1.0, level))),
        "faded": math.log(max(0.05, old_peak / max(1.0, level))),
        "fav": min(0.25, fav_share),
        "sess": min(40.0, session),
        "logdays": math.log(max(1, age)),
        "nz": active_days / 14.0,
        "launch": is_launch,
        "launch_fav": is_launch * fav_share,
        "launch_sess": is_launch * session / 20.0,
        "launch_lvl": is_launch * math.log1p(level),
        "flatq": is_flat * fav_share * 2.0,
        "flat_q": is_flat * fav_share * session / 20.0,
        "flat_q2": is_flat * fav_share,
    }


def _score(model, vector):
    total = model["intercept"]
    for coef, name in zip(model["coef"], model["fields"]):
        total += coef * (vector[name] - model["mean"][name]) / model["scale"][name]
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def _week_drift(games):
    """Platform-wide drift: late-window daily visits over early-window."""
    if not games:
        return 1.0
    width = len(games[0]["daily_visits"])
    half = width // 2
    if half == 0 or width - half == 0:
        return 1.0
    early = sum(sum(g["daily_visits"][d] for g in games)
                for d in range(half)) / half
    late = sum(sum(g["daily_visits"][d] for g in games)
               for d in range(half, width)) / (width - half)
    return late / max(1.0, early)


def _validate_answer(ranked, snapshot):
    """Check the ranked list against the answer rules; return violations.

    The grader fails a test outright for an invalid answer (more than
    10 ids, a repeated id, a non-string id, or an id that is not an
    eligible game of this snapshot), so the list is checked here and
    a bad answer is never written.
    """
    violations = []
    if len(ranked) > 10:
        violations.append("ranked list has %d ids, at most 10 allowed"
                          % len(ranked))
    seen = set()
    by_id = {record["id"]: record for record in snapshot["games"]}
    for gid in ranked:
        if not isinstance(gid, str):
            violations.append("ranked id %r is not a string" % (gid,))
            continue
        if gid in seen:
            violations.append("ranked id %r appears more than once" % gid)
        seen.add(gid)
        record = by_id.get(gid)
        if record is None:
            violations.append("ranked id %r is not a game in this snapshot"
                              % gid)
        elif record["visits"] >= 25000:
            violations.append("ranked id %r has %d visits, not eligible"
                              % (gid, record["visits"]))
    return violations


def choose(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot["games"]
    drift = _week_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    ranked = []
    for record in games:
        if record["visits"] >= 25000:
            continue
        vector = _game_vector(record)
        prob = (_score(_WEIGHTS["A"], vector) +
                _score(_WEIGHTS["B"], vector)) / 2.0
        ranked.append((prob, record["id"]))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    limit = CAP_VIRAL if drift >= DRIFT_VIRAL else CAP_NORMAL
    return [gid for prob, gid in ranked if prob >= P_MIN][:limit]


def _resolve_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    found = [n for n in os.listdir("/input") if n.endswith(".in")]
    if len(found) != 1:
        raise SystemExit("expected exactly one .in file in /input, got %r"
                         % (found,))
    return (os.path.join("/input", found[0]),
            os.path.join("/output", found[0][:-3] + ".out"))


def run(argv):
    in_path, out_path = _resolve_paths(argv)
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    answer = {"ranked": choose(snapshot)}
    violations = _validate_answer(answer["ranked"], snapshot)
    if violations:
        for problem in violations:
            print("ERROR: invalid answer: %s" % problem, file=sys.stderr)
        return 1
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv))
