"""Event-aware and sample-aware detector metrics."""
import numpy as np

def contiguous_events(binary, max_gap=0):
    flags = np.asarray(binary, dtype=bool)
    indices = np.flatnonzero(flags)
    if len(indices) == 0:
        return []
    events = []
    start = previous = int(indices[0])
    for idx in indices[1:]:
        idx = int(idx)
        if idx - previous <= max_gap + 1:
            previous = idx
        else:
            events.append((start, previous))
            start = previous = idx
    events.append((start, previous))
    return events

def evaluate_detector(alarms, attack_labels, time, clean_reference_mask=None,
                      event_merge_gap_samples=2):
    alarms = np.asarray(alarms, dtype=bool)
    labels = np.asarray(attack_labels, dtype=bool)
    time = np.asarray(time, dtype=float)
    if not (len(alarms) == len(labels) == len(time)):
        raise ValueError("alarms, labels, and time must have equal lengths")

    attack_count = int(labels.sum())
    detected_samples = int(np.sum(alarms & labels))
    sample_tpr = detected_samples / attack_count if attack_count else float("nan")

    if clean_reference_mask is None:
        clean_reference_mask = ~labels
    clean_mask = np.asarray(clean_reference_mask, dtype=bool)
    clean_fpr = float(np.mean(alarms[clean_mask]) * 100.0) if clean_mask.any() else float("nan")

    attack_events = contiguous_events(labels)
    alarm_events = contiguous_events(alarms, event_merge_gap_samples)
    detected_event_delays = []
    detected_events = 0
    for start, end in attack_events:
        hits = np.flatnonzero(alarms[start:end+1])
        if len(hits):
            detected_events += 1
            first = start + int(hits[0])
            detected_event_delays.append(float(time[first] - time[start]))

    # Count alarm events that do not overlap an attack as clean false-alarm events.
    # Estimate false alarms/day only over the explicitly selected clean exposure
    # (normally the pre-attack interval), not over the attack/recovery period.
    clean_alarm_events = contiguous_events(alarms & clean_mask, event_merge_gap_samples)
    false_alarm_events = len(clean_alarm_events)
    clean_times = time[clean_mask]
    clean_duration_seconds = (
        max(float(clean_times[-1] - clean_times[0]), 1e-9)
        if len(clean_times) > 1 else 0.0
    )
    duration_days = clean_duration_seconds / 86400.0
    false_alarms_per_day = (
        false_alarm_events / duration_days if duration_days > 0 else float("nan")
    )

    return {
        "sample_detection_rate_percent": float(sample_tpr * 100.0),
        "clean_sample_false_alarm_rate_percent": clean_fpr,
        "attack_event_detection_rate_percent": (
            float(100.0 * detected_events / len(attack_events)) if attack_events else float("nan")
        ),
        "mean_detection_delay_seconds": (
            float(np.mean(detected_event_delays)) if detected_event_delays else None
        ),
        "false_alarm_events": int(false_alarm_events),
        "false_alarms_per_day": float(false_alarms_per_day),
        "attack_samples": attack_count,
        "detected_attack_samples": detected_samples
    }
