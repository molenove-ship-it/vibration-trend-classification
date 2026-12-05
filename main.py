"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...elapsed days, strictly increasing...],
   "values": [...positive amplitudes...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output),
same stem, {"label": <one of five>, "onset_time": <number|null>}.

Method (original, stdlib only, deterministic):
  1. Separate inactive floor readings from active ones with local
     75th-percentile levels (narrow +-6 and wide +-25 windows). A
     run of >=2 consecutive floor readings is an inactive period;
     an isolated floor dip inside active data is a sensor glitch
     (counts as an active reading, value ignored).
  2. Rules A/B: <15 active readings, or active span <14 days, is
     insufficient_data.
  3. Forward scan on the median-smoothed active series for the first
     departure above an adaptive threshold (baseline from the first
     8 smoothed values, noise from their log-MAD). A departure must
     confirm: >=6 readings before it spanning >=10 days, >=7 at or
     after it spanning >=14 days, and sustained elevation after it.
  4. Rule C: a clear upward departure only in the last 2-5 readings
     is insufficient_data (too little to confirm).
  5. Shape: a departure that peaks then falls most of the way back
     to baseline is spike_recovery; otherwise the end level versus
     the middle level (plus the log-slope over the last half) decides
     sustained_rise vs step_stable. Onset is the midpoint of the
     bracket between the last pre-departure and first post-departure
     active readings.
"""

import bisect
import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def _med_sorted(s):
    m = len(s)
    if m == 0:
        return 0.0
    h = m // 2
    if m % 2:
        return s[h]
    return 0.5 * (s[h - 1] + s[h])


def _quant_sorted(s, q):
    m = len(s)
    if m == 0:
        return 0.0
    if m == 1:
        return s[0]
    pos = q * (m - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= m:
        return s[-1]
    return s[lo] * (1.0 - frac) + s[lo + 1] * frac


def _sliding_quantile(vals, half, q):
    """q-quantile of vals over index window [i-half, i+half] for each i."""
    n = len(vals)
    out = [0.0] * n
    win = []
    for j in range(0, min(n, half + 1)):
        bisect.insort(win, vals[j])
    for i in range(n):
        out[i] = _quant_sorted(win, q)
        rem = i - half
        if rem >= 0:
            k = bisect.bisect_left(win, vals[rem])
            if k < len(win) and win[k] == vals[rem]:
                win.pop(k)
        add = i + half + 1
        if add < n:
            bisect.insort(win, vals[add])
    return out


def _trailing_quantile(vals, width, q):
    """q-quantile of vals over index window [i-width, i] for each i."""
    n = len(vals)
    out = [0.0] * n
    win = []
    for i in range(n):
        bisect.insort(win, vals[i])
        rem = i - width - 1
        if rem >= 0:
            k = bisect.bisect_left(win, vals[rem])
            if k < len(win) and win[k] == vals[rem]:
                win.pop(k)
        out[i] = _quant_sorted(win, q)
    return out


def _leading_quantile(vals, width, q):
    """q-quantile of vals over index window [i, i+width] for each i."""
    n = len(vals)
    out = [0.0] * n
    win = []
    for i in range(n - 1, -1, -1):
        bisect.insort(win, vals[i])
        rem = i + width + 1
        if rem < n:
            k = bisect.bisect_left(win, vals[rem])
            if k < len(win) and win[k] == vals[rem]:
                win.pop(k)
        out[i] = _quant_sorted(win, q)
    return out


def _median(vals):
    return _med_sorted(sorted(vals))


def classify(t, v):
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)

    # ---- 1. floor / inactive / glitch separation ----
    # A reading is floor (inactive) when it is far below the local active
    # level. The reference is the lower of the past-30 and future-30 90th
    # percentiles: taking the minimum keeps a genuine pre-step old level
    # from being flagged by the future high level, while a floor reading
    # is low against both sides. A wide symmetric 75th percentile with a
    # small factor is a backstop for the middle of long floor stretches.
    past90 = _trailing_quantile(v, 30, 0.90)
    fut90 = _leading_quantile(v, 30, 0.90)
    wide75 = _sliding_quantile(v, 25, 0.75)
    floor = [False] * n
    for i in range(n):
        ref = past90[i] if past90[i] < fut90[i] else fut90[i]
        if v[i] < 0.30 * ref or v[i] < 0.18 * wide75[i]:
            floor[i] = True

    inactive = [False] * n
    glitch = [False] * n
    i = 0
    while i < n:
        if not floor[i]:
            i += 1
            continue
        j = i
        while j < n and floor[j]:
            j += 1
        if j - i >= 2:
            for k in range(i, j):
                inactive[k] = True
        else:
            # isolated floor dip: a glitch if surrounded by active data,
            # otherwise an inactive reading at the series edge.
            if i > 0 and j < n:
                glitch[i] = True
            else:
                inactive[i] = True
        i = j

    active_t = []
    fit_t = []
    fit_v = []
    for i in range(n):
        if inactive[i]:
            continue
        active_t.append(t[i])
        if not glitch[i]:
            fit_t.append(t[i])
            fit_v.append(v[i])

    # ---- 2. rules A / B ----
    if len(active_t) < 15:
        return ("insufficient_data", None)
    if active_t[-1] - active_t[0] < 14.0:
        return ("insufficient_data", None)
    if not fit_v:
        return ("insufficient_data", None)

    # ---- 3. forward scan for a confirmed departure ----
    s = _sliding_quantile(fit_v, 2, 0.5)
    m = len(fit_v)
    head = s[:12]
    # Baseline: 35th percentile of the first 12 smoothed values. It sits
    # just below the median, so a short early transient (a restart bump)
    # cannot inflate it, while it does not under-read a noisy baseline
    # the way a low quantile would.
    base = _quant_sorted(sorted(head), 0.35)
    if base <= 0.0:
        base = _med_sorted(sorted(fit_v))
    if base <= 0.0:
        return ("no_change", None)

    def _sigma_from(vals):
        if len(vals) < 2:
            return 0.05
        diffs = []
        for a, b in zip(vals, vals[1:]):
            if a > 0.0 and b > 0.0:
                diffs.append(abs(math.log(b / a)))
        if not diffs:
            return 0.05
        sig = _med_sorted(sorted(diffs)) / math.sqrt(2.0)
        if sig < 0.02:
            sig = 0.02
        if sig > 0.30:
            sig = 0.30
        return sig

    # Noise scale from the point-to-point jitter of the smoothed series
    # only. A spread-based (MAD) estimate is NOT used: it conflates a
    # slow baseline wander/drift with noise, and it pushes the threshold
    # so high that a small step (+18%) is caught days late or never.
    # Wander crossings are filtered downstream by the prelude test and
    # by the confirmation's no-dip requirement.
    sigma = _sigma_from(s[:20])
    thresh = base * math.exp(max(0.12, 3.5 * sigma))
    if os.environ.get("DEBUG_VIB"):
        print(
            "DBG n=%d fit=%d base=%.4f sigma=%.4f thresh=%.4f"
            % (len(t), m, base, sigma, thresh),
            file=sys.stderr,
        )

    dep = -1
    j = 0
    rebaselined = 0
    while j < m:
        if s[j] > thresh:
            # Prelude test: a small level shift that sits for ~10 days
            # and is followed by a much larger rise is a drift /
            # recurring operating level, not the scored onset. The
            # window is the next 10 days (at least 5 readings). It must
            # be flat in TREND (fitted log-slope over the window totals
            # under 10%): a slow rise gains ~30% over 10 days and so is
            # not a plateau, even though its max/min range looks flat.
            # A fixed percentage band around the crossing level is wrong
            # here: it swallows the early rise, so the flatness test
            # then sees the rise and rejects the prelude.
            w = j + 5
            while w < m and fit_t[w] <= fit_t[j] + 10.0:
                w += 1
            if rebaselined < 3 and w - j >= 5 and w < m:
                win = s[j:w]
                win_t = fit_t[j:w]
                win_days = win_t[-1] - win_t[0]
                win_level = _median(win)
                max_after = max(s[w:])
                # least-squares log-slope over the window
                ys = [math.log(x) for x in win if x > 0.0]
                trend = 99.0
                if len(ys) == len(win_t) and len(ys) >= 3:
                    mx = sum(win_t) / len(win_t)
                    my = sum(ys) / len(ys)
                    num = sum((a - mx) * (b - my) for a, b in zip(win_t, ys))
                    den = sum((a - mx) * (a - mx) for a in win_t)
                    if den > 0.0:
                        trend = abs(num / den) * (win_t[-1] - win_t[0])
                flat_range = (max(win) / min(win)) if min(win) > 0.0 else 99.0
                if (
                    win_days >= 8.0
                    and trend < 0.10
                    and flat_range < 1.5
                    and max_after > 1.6 * s[j]
                    and win_level < base * 1.5
                ):
                    if os.environ.get("DEBUG_VIB"):
                        print(
                            "DBG prelude j=%d t=%.2f win_days=%.1f win_level=%.4f max_after=%.4f -> rebaseline"
                            % (j, fit_t[j], win_days, win_level, max_after),
                            file=sys.stderr,
                        )
                    base = win_level
                    sigma = _sigma_from(s[j:w])
                    # The window is a verified flat level, so a lower
                    # floor is justified here: it lets the rise that
                    # follows the plateau be caught near its start.
                    thresh = base * math.exp(max(0.10, 3.5 * sigma))
                    rebaselined += 1
                    j = w
                    continue
                if os.environ.get("DEBUG_VIB"):
                    print(
                        "DBG cand j=%d t=%.2f s=%.4f win_days=%.1f win_level=%.4f trend=%.3f flat_range=%.3f max_after=%.4f"
                        % (j, fit_t[j], s[j], win_days, win_level, trend, flat_range, max_after),
                        file=sys.stderr,
                    )
            tj = fit_t[j]
            pre_n = bisect.bisect_left(active_t, tj)
            pre_span = (active_t[pre_n - 1] - active_t[0]) if pre_n > 0 else 0.0
            post_n = len(active_t) - pre_n
            post_span = active_t[-1] - tj
            if pre_n >= 6 and pre_span >= 10.0 and post_n >= 7 and post_span >= 14.0:
                nxt = fit_v[j:j + 7]
                # Sustained elevation: the next week stays above the
                # threshold AND never dips back to the baseline. A lone
                # noise spike fails the dip test.
                if nxt and _median(nxt) > thresh and min(nxt) > base:
                    dep = j
                    break
                # Spike path: a run of at least 4 consecutive readings
                # above the baseline (noise-tolerant bar), spanning 2
                # days and peaking over 1.35x the baseline, whose
                # elevation does NOT keep growing afterwards: the peak
                # over the next 14 readings stays within 1.3x the peak
                # over the first 7. A noise peak at the foot of a real
                # rise fails that last test, because the rise keeps
                # climbing far past the peak.
                run = 0
                run_max = 0.0
                run_t0 = None
                run_t1 = None
                for kk in range(j, min(m, j + 12)):
                    if fit_v[kk] > base * 0.95:
                        if run == 0:
                            run_t0 = fit_t[kk]
                        run += 1
                        run_t1 = fit_t[kk]
                        if fit_v[kk] > run_max:
                            run_max = fit_v[kk]
                    else:
                        break
                peak7 = max(fit_v[j:j + 7]) if j + 7 <= m else max(fit_v[j:])
                peak14 = max(fit_v[j:j + 14]) if j + 14 <= m else max(fit_v[j:])
                if (
                    run >= 4
                    and run_max > base * 1.35
                    and run_t1 - run_t0 >= 2.0
                    and peak14 < peak7 * 1.3
                ):
                    dep = j
                    break
                j += 1
                continue
            if post_n < 7 or post_span < 14.0:
                # tail: nothing later can confirm a departure.
                break
            j += 1
            continue
        j += 1

    if dep < 0:
        # ---- 4. rule C: clear upward departure only at the very end ----
        k = 0
        while k < min(7, m) and fit_v[m - 1 - k] > base * 1.2:
            k += 1
        if 2 <= k <= 7:
            tail = fit_v[m - k:]
            if _median(tail) > base * 1.25 and tail[-1] >= tail[0] * 0.8:
                pre_max = max(s[:m - k]) if m - k > 0 else 0.0
                if pre_max <= base * 1.25:
                    return ("insufficient_data", None)
        return ("no_change", None)

    # ---- 5. shape classification ----
    post = fit_v[dep:]
    post_t = fit_t[dep:]
    pn = len(post)
    end_n = max(5, pn // 4)
    end_level = _median(post[-end_n:])
    # Peak: the highest smoothed level in the first 14 days after the
    # departure. A whole-post 90th percentile understates a brief spike
    # (the spike is only ~10% of a long post segment, so the quantile
    # lands on the recovered baseline); the early window catches the
    # elevation itself. For a step or a rise the early peak is at most
    # the plateau / early-rise level, so the spike test below still
    # separates them by the end level.
    pk = dep
    while pk < m and fit_t[pk] <= fit_t[dep] + 14.0:
        pk += 1
    peak = max(s[dep:pk]) if pk > dep else s[dep]
    if pn >= 6:
        mid_level = _median(post[pn // 3:2 * pn // 3])
    else:
        mid_level = _median(post)
    n_high = sum(1 for x in post if x > base * 1.35)

    if peak > base * 1.35 and n_high >= 4 and end_level < base + 0.6 * (peak - base):
        label = "spike_recovery"
    else:
        # log-slope over the last half of the post segment.
        half = post[pn // 2:]
        half_t = post_t[pn // 2:]
        rise = False
        if end_level > mid_level * 1.08:
            rise = True
        elif len(half) >= 3 and half_t[-1] > half_t[0]:
            xs = half_t
            ys = [math.log(x) for x in half if x > 0.0]
            if len(ys) == len(xs) and len(ys) >= 3:
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
                den = sum((a - mx) * (a - mx) for a in xs)
                if den > 0.0:
                    slope = num / den
                    if slope * (xs[-1] - xs[0]) > math.log(1.08):
                        rise = True
        label = "sustained_rise" if rise else "step_stable"

    # onset: midpoint of the bracket around the first departure reading.
    if dep > 0:
        onset = 0.5 * (fit_t[dep - 1] + fit_t[dep])
    else:
        onset = fit_t[0]
    if onset < t[0]:
        onset = t[0]
    if onset > t[-1]:
        onset = t[-1]
    return (label, onset)


def solve_one(in_path, out_path):
    label = "insufficient_data"
    onset = None
    t0 = None
    t1 = None
    try:
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        if len(t) == len(v) and len(t) >= 1:
            t0 = t[0]
            t1 = t[-1]
            label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = t0 if t0 is not None else 0.0
        if t0 is not None:
            if onset < t0:
                onset = t0
            if onset > t1:
                onset = t1
        onset = round(float(onset), 4)
    else:
        onset = None
    obj = {"label": label, "onset_time": onset}
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")
    except OSError:
        pass


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        solve_one(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
