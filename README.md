# Vibration Trend Classification and Onset Estimation

Classify a vibration series and estimate when its baseline changed.

Entry for the make.fun bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

![competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/molenove-ship-it/vibration-trend-classification/rank.svg)
![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/molenove-ship-it/vibration-trend-classification/reward.svg)

## How it works

`main.py` (Python standard library only, deterministic) reads one JSON line
per case from `MAKEFUN_INPUT_DIR` (default `/input`) — `{"timestamps":
[...elapsed days...], "values": [...positive amplitudes...]}` — and writes
one JSON line per case to `MAKEFUN_OUTPUT_DIR` (default `/output`) with
`{"label": <one of five>, "onset_time": <number|null>}`.

Method, in brief:

1. Separate inactive floor readings from active ones with local
   75th-percentile levels. A run of 2+ consecutive floor readings is an
   inactive period; an isolated floor dip inside active data is a sensor
   glitch (counts as active, value ignored).
2. Under 15 active readings, or an active span under 14 days, is
   `insufficient_data`.
3. Forward scan on the median-smoothed active series for the first
   departure above an adaptive threshold (baseline from the first
   smoothed values, noise from their log-MAD), with a confirmation test
   (enough readings/days before and after, sustained elevation).
4. A clear upward departure only in the last 2–5 readings is
   `insufficient_data` (too little to confirm).
5. Shape: a departure that peaks then falls most of the way back to
   baseline is `spike_recovery`; otherwise the end level versus the
   middle level (plus the log-slope over the last half) decides
   `sustained_rise` vs `step_stable`. Onset is the midpoint of the
   bracket between the last pre-departure and first post-departure
   active readings.

Run it with:

```sh
python3 main.py
```
