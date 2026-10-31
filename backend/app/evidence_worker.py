"""Run the same durable evidence commands from a scheduler or a local terminal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from .evidence_api import CommandRequest, create_job, run_command
from .services.evidence_store import EvidenceStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["refresh", "repair-data", "analyze", "validate", "learn-forward", "audit"])
    parser.add_argument("--tickers", default="", help="Comma-separated symbols; empty refresh uses current S&P 500")
    args = parser.parse_args()
    request = CommandRequest(command=args.command, tickers=[t for t in args.tickers.split(",") if t.strip()])
    store = EvidenceStore()
    job_id = create_job(store, request)
    run_command(store, job_id, request)
    result = next(j for j in store.jobs() if j["id"] == job_id)
    print(json.dumps(result, indent=2))
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
