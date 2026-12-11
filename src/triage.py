"""
triage.py
---------
Maps a model prediction (class + confidence) to a triage priority.

Kept as an explicit, auditable rule table rather than something learned
end-to-end — for a safety-relevant recommendation, a human reviewer
should be able to read exactly what the system does.

Confidence-based escalation: if the model isn't confident, we escalate
to the more urgent tier rather than trusting a shaky "routine" call.
This trades some over-triage (extra caution) for reduced under-triage
risk, which is the stated project goal.
"""

CLASS_NAMES = ["first_degree", "second_degree", "third_degree"]

BASE_PRIORITY = {
    "first_degree": "routine",
    "second_degree": "urgent",
    "third_degree": "immediate",
}

# If confidence is below this, escalate one tier.
LOW_CONFIDENCE_THRESHOLD = 0.60

ESCALATION = {
    "routine": "urgent",
    "urgent": "immediate",
    "immediate": "immediate",  # already at ceiling
}


def get_triage_priority(predicted_class: str, confidence: float) -> dict:
    """
    predicted_class: one of CLASS_NAMES
    confidence: softmax probability of the predicted class, 0-1

    Returns a dict with the final priority, whether escalation occurred,
    and a human-readable reason (for display in the app / report).
    """
    if predicted_class not in BASE_PRIORITY:
        raise ValueError(f"Unknown class '{predicted_class}', expected one of {CLASS_NAMES}")

    base = BASE_PRIORITY[predicted_class]
    escalated = confidence < LOW_CONFIDENCE_THRESHOLD
    final = ESCALATION[base] if escalated else base

    reason = (
        f"Predicted {predicted_class.replace('_', '-')} with {confidence:.0%} confidence "
        f"({'below' if escalated else 'above'} the {LOW_CONFIDENCE_THRESHOLD:.0%} confidence "
        f"threshold), so priority is "
        + (f"escalated from {base} to {final} as a safety margin."
           if escalated else f"set to {final}.")
    )

    return {"priority": final, "base_priority": base, "escalated": escalated, "reason": reason}


if __name__ == "__main__":
    print(get_triage_priority("first_degree", 0.92))
    print(get_triage_priority("first_degree", 0.45))
    print(get_triage_priority("third_degree", 0.55))
