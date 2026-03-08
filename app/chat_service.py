import os

from .rag_pipeline import generate_answer

sessions = {}


def _parse_positive_int(raw_value, default_value):
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return default_value

    return value if value > 0 else default_value


def _max_history_items():
    # Preferred setting: number of user+assistant turns to keep.
    turns_raw = os.getenv("CHAT_HISTORY_MAX_TURNS")
    if turns_raw is not None:
        turns = _parse_positive_int(turns_raw, 6)
        return max(2, turns * 2)

    # Backward compatibility: direct number of history lines/items.
    items_raw = os.getenv("CHAT_HISTORY_MAX_ITEMS", "12")
    items = _parse_positive_int(items_raw, 12)

    return max(2, items)


def _trim_history(history):
    max_items = _max_history_items()
    if len(history) <= max_items:
        return history
    return history[-max_items:]


def chat(session_id, message):

    history = _trim_history(sessions.get(session_id, []))

    history_text = "\n".join(history)

    reply, docs, tokens_used, _scores = generate_answer(message, history_text)

    history.append(f"User: {message}")
    history.append(f"Assistant: {reply}")
    history = _trim_history(history)

    sessions[session_id] = history

    return {
        "reply": reply,
        "tokensUsed": tokens_used,
        "retrievedChunks": len(docs)
    }
