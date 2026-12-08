
import numpy as np
from src.drift import DriftAwareRecalibrator

# Historical scores establish the initial reference.
history = np.linspace(0.1, 0.8, 500)

recalibrator = DriftAwareRecalibrator(
    quantile=0.98,
    max_history=5000,
    min_reference=100,
).fit(history)

# Batch 1: score using the initial historical reference.
batch1 = np.linspace(0.2, 0.9, 100)

result1 = recalibrator.process_batch(
    batch_scores=batch1,
    batch_start="2010-10-01",
    drift_score=0.1,
    drift_limit=0.5,
)

print("Batch 1 threshold used:", result1["threshold_used"])
print("Batch 1 alerts:", result1["alerts"].sum())
print("Batch 1 drift detected:", result1["drift_detected"])

# Batch 2: simulated drift is detected.
batch2 = np.linspace(0.5, 1.2, 100)

result2 = recalibrator.process_batch(
    batch_scores=batch2,
    batch_start="2010-10-08",
    drift_score=0.8,
    drift_limit=0.5,
)

print("\nBatch 2 threshold used:", result2["threshold_used"])
print("Batch 2 alerts:", result2["alerts"].sum())
print("Batch 2 drift detected:", result2["drift_detected"])
print("Threshold for next batch:", result2["threshold_next_batch"])

print("\nRecalibration log:")
print(recalibrator.get_log().to_string(index=False))

# Basic chronological safety check.
assert result2["threshold_used"] == result1["threshold_next_batch"]
print("\nPASS: Each batch uses a threshold available before that batch.")
