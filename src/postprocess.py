"""Domain-aware post-processing and formatting for extracted form fields and handwritten notes."""

import re


def clean_punctuation_spacing(text: str) -> str:
    """Normalize whitespace around brackets, hyphens, and sentence punctuation."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+([,.;:?!])", r"\1", s)
    s = re.sub(r"\s*-\s*", "-", s)
    return s.strip()


def format_date_string(text: str) -> str:
    """Normalize extracted handwritten dates into DD/MM/YYYY when parsed components match."""
    raw = clean_punctuation_spacing(text)
    raw_clean = re.sub(r"\s*[.,;]+$", "", raw)
    # Collapse common slash-as-'1' artifacts around 4-digit years (e.g. '10 1/2 12026' -> '10/12/2026')
    normalized = re.sub(r"\b1/2\b", "12", raw_clean)
    normalized = re.sub(r"\b1((?:19|20)\d{2})\b", r"\1", normalized)
    digits = re.sub(r"\D", "", normalized)
    if len(digits) == 8:
        return f"{digits[:2]}/{digits[2:4]}/{digits[4:]}"
    return raw_clean


def _fix_digit_lookalikes(token: str) -> str:
    """Map common OCR alpha lookalikes back to digits inside mostly-numeric tokens."""
    if sum(c.isdigit() for c in token) < max(3, len(token) // 2):
        return token
    trans = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "S": "5", "B": "8"})
    return token.translate(trans)


def format_course_code(text: str) -> str:
    """Clean spacing and trailing punctuation on structured alphanumeric course codes."""
    s = clean_punctuation_spacing(text)
    s = re.sub(r"\s*[.,;]+$", "", s)
    s = re.sub(r"\(\s*(pr)\s*\)", "(Pr)", s, flags=re.IGNORECASE)
    # Repair numeric suffix digits when OCR misreads leading 7/0/2 after 3-letter prefix (e.g. BCAT7207)
    m_lead = re.match(r"^([A-Za-z]{3})([TtOoZz])(\d{3,6})(.*)$", s)
    if m_lead:
        prefix, lead_ch, tail_digits, rest = m_lead.groups()
        lead_fix = {"t": "7", "o": "0", "z": "2"}[lead_ch.lower()]
        s = f"{prefix}{lead_fix}{tail_digits}{rest}"
    else:
        m = re.match(r"^([A-Za-z]{2,4})([A-Za-z0-9]{4,7})(.*)$", s)
        if m:
            prefix, code_digits, rest = m.groups()
            fixed_digits = _fix_digit_lookalikes(code_digits)
            if any(c.isdigit() for c in code_digits):
                s = f"{prefix}{fixed_digits}{rest}"
    return s.strip()


def format_registration_number(text: str) -> str:
    """Clean handwritten registration numbers such as '23013001548 of 2023-2024'."""
    s = clean_punctuation_spacing(text)
    s = re.sub(r"\s*[.,;]+$", "", s)
    parts = [ _fix_digit_lookalikes(tok) for tok in s.split(" ") ]
    return " ".join(parts)


def format_form_field(field_name: str, field_type: str, raw_text: str) -> str:
    """Apply field-specific normalization without corrupting arbitrary custom fields."""
    text = clean_punctuation_spacing(raw_text)
    if not text:
        return ""

    key = field_name.lower()
    ft = field_type.lower()

    if ft == "digits" and "date" not in key:
        return re.sub(r"\D", "", text)

    if "date" in key:
        return format_date_string(text)

    if "registration" in key:
        return format_registration_number(text)

    if "course_code" in key:
        return format_course_code(text)

    if key == "semester":
        m = re.match(r"^(\d+)(st|nd|rd|th)?$", text, flags=re.IGNORECASE)
        if m:
            return f"{m.group(1)}{(m.group(2) or '').lower()}"
        return re.sub(r"\s*[.,;]+$", "", text)

    if key in ("gender", "course_name", "programme"):
        text = re.sub(r"\s*[.,;_-]+$", "", text).strip()
        if key == "gender":
            low = text.lower()
            if low.startswith("male"):
                return "Male"
            if low.startswith("female"):
                return "Female"
        return text

    return text


def format_notes_line(raw_line: str) -> str:
    """Clean extracted text for a single handwritten notebook line."""
    s = clean_punctuation_spacing(raw_line)
    # Restore space after bullet arrow / colon where appropriate
    s = re.sub(r"^(?:->|→)\s*", "-> ", s)
    return s.strip()
