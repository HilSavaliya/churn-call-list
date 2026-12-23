"""Protect untrusted text written to spreadsheet-compatible CSV files."""
def safe_csv_text(value):
    """Prefix formula-like text with an apostrophe; preserve ordinary values."""
    text = str(value)
    check = text.lstrip("\ufeff \t\r\n")
    if text.startswith(("\t", "\r", "\n")) or check.startswith(("=", "+", "-", "@")):
        return "'" + text
    return text
