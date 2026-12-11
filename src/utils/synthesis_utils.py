import re


def _merge_parts(parts, max_chars, joiner):
    chunks = []
    current = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks


def split_text(text, max_chars=150):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue
        parts = _merge_parts(sentence.split(","), max_chars, ", ")
        for i, part in enumerate(parts):
            if i < len(parts) - 1:
                part = part + ","
            if len(part) <= max_chars:
                chunks.append(part)
            else:
                chunks.extend(_merge_parts(part.split(" "), max_chars, " "))
    return chunks
