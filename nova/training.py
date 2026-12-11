"""Training entry point for NOVA-LM.

The training loop is kept behind one function so future releases can replace
the prototype trainer without changing the public command-line entry point.
"""

from .trainer import main as _trainer_main


def main() -> None:
    """Run the NOVA-LM trainer/console application."""
    _trainer_main()


__all__ = ["main"]
