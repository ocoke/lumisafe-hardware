# Locked evaluation preregistration

Status: **not signed; no production candidate may be selected**.

Before opening the test partition, the product/safety owner must date and sign numeric values for:

- minimum event-level fall recall and maximum miss count;
- maximum false alerts per observed device-day and required confidence interval;
- maximum time-to-detect from annotated onset and impact;
- the deployed-GRU recall non-inferiority margin;
- one optimization objective and one tie-breaker;
- the event matching window and duplicate-alert definition;
- the exact one-window, consecutive-window, or hysteresis policy;
- the fixed confidence handling, adapter variant, sample rate, native window, and threshold;
- provisional Pi 5 model load, latency, FPS, RSS, and thermal budgets.

The manifest split must already be locked by subject and environment/device group. Validation owns
all preprocessing, confidence treatment, calibration, threshold, and temporal-policy choices. Any
change after viewing a failed test requires a new untouched holdout. Upstream RGB/MediaPipe metrics
cannot supply these values.

Current conclusion: no candidate qualifies because the Lumisafe corpus, signed gates, acquired
candidate artifacts, and Raspberry Pi 5 acceptance measurements are not present in this repository.
