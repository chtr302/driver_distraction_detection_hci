"""Text output for the terminal and the service log."""
from __future__ import annotations


def say(text: str) -> None:
    """Prints a status line; a full disk must not stop the monitor."""
    try:
        print(text, flush=True)
    except OSError:
        pass
