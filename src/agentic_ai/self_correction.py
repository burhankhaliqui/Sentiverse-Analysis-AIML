def self_correct(original: dict, retry: dict) -> dict:
    if retry.get("confidence", 0) > original.get("confidence", 0):
        retry["self_correction_applied"] = True
        retry["previous_prediction"] = {
            "sentiment": original.get("sentiment"),
            "emotion": original.get("emotion"),
            "confidence": original.get("confidence"),
        }
        return retry
    original["self_correction_applied"] = False
    return original
