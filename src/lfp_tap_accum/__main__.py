"""Module execution hook for `python3 -m lfp_tap_accum`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
