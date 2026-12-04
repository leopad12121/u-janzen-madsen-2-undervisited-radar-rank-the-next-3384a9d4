"""Roblox breakout forecaster.

Reads one snapshot (JSON: {"snapshot_date", "games": [...]}) from
/input/<id>.in (or argv[1]) and writes {"ranked": [ids...]} to
/output/<id>.out (or argv[2]).  Stdlib only, deterministic.

Model: for each eligible game (< 25,000 visits) fit a log-linear trend
to its daily visits, then project the next 30 days with a calibrated
regression fitted on the 12 practice snapshots (log future mean daily
~ log level + growth + staying power + platform drift).  A one-day
spike is dropped from the fit.  Three hard-won guards, each measured
on the practice set:
- post-peak decline: a game whose daily peak was >=2 days ago and
  whose last day is under half the peak never broke out in practice
  (0 of 543 flagged games; median future ~70/day) -- excluded.
- new games: games <=4 days old are lottery tickets that pay off
  almost only in viral weeks -- their projected future is discounted
  4x outside viral weeks.
- week kind: the median eligible game's last-7/first-7 ratio
  (med_r77) separates viral (>=1.10) from dead (<0.90) weeks; quiet
  and normal weeks get short lists (at most 3 picks), viral weeks up
  to 8, dead weeks an empty list.
Growth is weighted 1.5x the regression fit: a breakout is a tail
event and the tail depends on growth far more than the conditional
mean the regression fits.
"""

import json
import math
import os
import sys

PARAMS = {
    # cap on fitted daily growth rate (negative growth is real signal:
    # fading launches and post-spike decay both go down)
    "g_max": 0.30,
    "g_min": -0.30,
    # drop a day from the fit when it exceeds this multiple of the
    # median active day (one-day spike guard)
    "spike_mult": 3.0,
    # OLS for log(mean future daily visits), fitted on the 12 practice
    # snapshots with post-peak-decline games excluded (R^2 ~ 0.68):
    # log fut ~ b0 + b_l*log(level) + b_g*g + b_s*stay + b_d*drift.
    # Growth does NOT compound for 30 days in the simulation (median
    # future/level is only ~2-3x even at g=0.3), so the projection is
    # level * exp(...) instead of exponential compounding.
    "b0": -0.956,
    "b_l": 1.000,
    "b_g": 3.596,
    "b_s": 0.326,
    "b_d": 0.547,
    # ranking weight on growth: breakouts are tail events, and the
    # tail depends on growth more than the conditional mean does
    "g_mult": 1.5,
    # list a game only when its projected 30-day total reaches this
    "list_threshold": 35000.0,
    # post-peak decline: peak >=2 days ago and last day under this
    # fraction of the peak -> exclude (0 of 543 broke out in practice)
    "flag_thresh": 0.5,
    # new games: at most this many days old, outside viral weeks their
    # projected future is multiplied by new_factor
    "new_days": 4,
    "new_factor": 0.25,
    # week kind from med_r77 (median eligible last7/first7 ratio):
    # viral at/above this, dead below dead_cut
    "viral_cut": 1.10,
    "dead_cut": 0.90,
    # max picks by week kind
    "cap_viral": 8,
    "cap_other": 3,
    # backup dead rule: best projection below this AND platform drift
    # below the cut -> empty list
    "dead_best": 40000.0,
    "dead_drift": 1.07,
}


def _loglin_fit(xs, ys):
    """Least-squares fit of ys ~ a + b*xs; returns (a, b)."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return ys[0], 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def project_game(g, pop_fav, pop_sess, p, drift=1.0):
    """Return (projected_total_30d, diagnostics dict) for one game."""
    dv = g.get("daily_visits") or []
    n = len(dv)
    if n == 0:
        return None, None
    # active days: from the first nonzero day (release) onward
    k = 0
    while k < n and dv[k] <= 0:
        k += 1
    if k >= n:
        return None, None
    act_idx = list(range(k, n))
    act = [dv[i] for i in act_idx]
    if sum(act) <= 0:
        return None, None
    # one-day spike guard: drop the single largest day if it towers
    # over the median active day
    med = _median(act)
    keep = list(act_idx)
    if med > 0 and max(act) > p["spike_mult"] * med:
        worst = max(act_idx, key=lambda i: dv[i])
        keep = [i for i in act_idx if i != worst]
        if len(keep) < 2:
            keep = act_idx
    xs = [float(i) for i in keep]
    ys = [math.log(dv[i] + 1.0) for i in keep]
    a, b = _loglin_fit(xs, ys)
    growth_full = math.exp(b) - 1.0
    level_full = max(math.exp(a + b * (n - 1)) - 1.0, 0.0)
    # recent-7-day fit: the current state, not the 14-day average.
    # A spike's decaying tail and a fading launch both look hot on the
    # full fit and cold on the recent fit; when the recent fit is
    # clearly negative, trust it over the full fit.
    rec = [i for i in keep if i >= n - 7]
    if len(rec) >= 3:
        xs2 = [float(i) for i in rec]
        ys2 = [math.log(dv[i] + 1.0) for i in rec]
        a2, b2 = _loglin_fit(xs2, ys2)
        growth_rec = math.exp(b2) - 1.0
    else:
        growth_rec = growth_full
    growth = growth_full if growth_rec >= -0.02 else min(growth_full, growth_rec)
    growth = min(max(growth, p["g_min"]), p["g_max"])
    # recent level (median of the last few active days) as a floor:
    # a game that just inflected up should not be held to the 14-day fit
    level = level_full
    recent = _median(dv[max(k, n - 5):])
    if recent > level:
        level = 0.5 * level + 0.5 * recent
    if level <= 0:
        return None, None
    # staying power: favorites share and session length vs population
    fav = (g.get("favorites") or 0) / g["visits"] if g.get("visits") else 0.0
    sess = g.get("avg_session_min") or 0.0
    stay = 0.5 * (fav / pop_fav if pop_fav > 0 else 1.0) \
        + 0.5 * (sess / pop_sess if pop_sess > 0 else 1.0)
    stay = min(max(stay, 0.4), 1.6)
    # calibrated projection: future mean daily = level * exp(...),
    # NOT level compounded at the fitted rate (the simulation's growth
    # does not persist at that rate for 30 days).  Growth is weighted
    # g_mult times the fitted coefficient: a breakout is a tail event
    # and the tail depends on growth far more than the mean does.
    log_fut = (p["b0"] + p["b_l"] * math.log(level)
               + p["b_g"] * p["g_mult"] * growth
               + p["b_s"] * stay + p["b_d"] * drift)
    fut = math.exp(log_fut)
    visits = g.get("visits") or 0
    total = float(visits) + 30.0 * fut
    # post-peak decline flag: the series peaked >=2 days ago and the
    # last day is under flag_thresh of the peak
    imax = max(range(n), key=lambda i: dv[i])
    flagged = (imax <= n - 3 and dv[imax] > 0
               and dv[-1] < p["flag_thresh"] * dv[imax])
    diag = {
        "level": level, "growth": growth, "stay": stay,
        "fav": fav, "sess": sess, "total": total, "fut": fut,
        "flagged": flagged, "days": g.get("days_since_release") or 0,
    }
    return total, diag


def rank_games(games, p=None):
    """Return the ranked list of eligible game ids (at most 10)."""
    p = dict(PARAMS if p is None else p)
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    if not elig:
        return []
    pop_fav = _median([(g.get("favorites") or 0) / g["visits"]
                       for g in elig if g.get("visits")])
    pop_sess = _median([g.get("avg_session_min") or 0.0 for g in elig])
    # platform drift: total daily visits over ALL games, last half vs
    # first half -- the week kind (viral / normal / quiet / dead) shows
    # here and scales every game's future growth
    n_days = len(games[0].get("daily_visits") or []) if games else 0
    drift = 1.0
    if n_days >= 2:
        half = n_days // 2
        first = sum(sum((gg.get("daily_visits") or [])[:half]) for gg in games)
        last = sum(sum((gg.get("daily_visits") or [])[half:]) for gg in games)
        if first > 0:
            drift = last / first
    # week kind from the median eligible game's last-7/first-7 ratio:
    # viral weeks sit >= 1.10, dead weeks < 0.90 in every practice week
    r77 = []
    for g in elig:
        dv = g.get("daily_visits") or []
        if not dv:
            continue
        w = min(7, len(dv))
        f7 = sum(dv[:w]) / w
        l7 = sum(dv[-w:]) / w
        r77.append(l7 / f7 if f7 > 0 else 0.0)
    med_r77 = _median(r77) if r77 else 1.0
    scored = []
    for g in elig:
        total, diag = project_game(g, pop_fav, pop_sess, p, drift)
        if total is None or diag["flagged"]:
            continue
        # new games are lottery tickets that pay off almost only in
        # viral weeks: discount their projected future outside them
        if diag["days"] <= p["new_days"] and med_r77 < p["viral_cut"]:
            total = float(g.get("visits") or 0) + 30.0 * diag["fut"] * p["new_factor"]
        scored.append((total, g["id"], diag))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    best = scored[0][0]
    # dead-week rules: a dead week (by med_r77) yields an empty list,
    # and so does a week whose best projection is weak on a flat/down
    # platform -- a wrong non-empty list on a no-breakout week scores 0
    if med_r77 < p["dead_cut"]:
        return []
    if best < p["dead_best"] and drift < p["dead_drift"]:
        return []
    cap = p["cap_viral"] if med_r77 >= p["viral_cut"] else p["cap_other"]
    picks = [gid for total, gid, _ in scored
             if total >= p["list_threshold"]][:cap]
    return picks


def main():
    inp = None
    outp = None
    if len(sys.argv) >= 2:
        inp = sys.argv[1]
        if len(sys.argv) >= 3:
            outp = sys.argv[2]
    if inp is None:
        in_dir = "/input"
        try:
            names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        except OSError:
            names = []
        if names:
            case = names[0][:-3]
            inp = os.path.join(in_dir, names[0])
            outp = os.path.join("/output", case + ".out")
    if inp is None:
        data = json.load(sys.stdin)
        ranked = rank_games(data.get("games", []))
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
        return
    with open(inp, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_games(data.get("games", []))
    text = json.dumps({"ranked": ranked}) + "\n"
    if outp is None:
        sys.stdout.write(text)
        return
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
