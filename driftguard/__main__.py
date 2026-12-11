"""Module entrypoint allowing `python -m driftguard` execution."""

from driftguard.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
