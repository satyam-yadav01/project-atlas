"""
PROJECT ATLAS — Persistent Shift Handover Query Tool (Level 2 Black Box)
Usage:
  python candidate/black-box/handover.py
  python candidate/black-box/handover.py --query speedScale
"""

import argparse
import json
from pathlib import Path

STORE_PATH = Path(__file__).resolve().parent / "handover.json"


def load_handover() -> dict:
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def print_brief(data: dict, query: str = "") -> None:
    q = query.strip().lower()
    print(f"=== {data['workcell']} Handover (updated {data['lastUpdated']}) ===\n")

    print("VERIFIED FACTS:")
    for item in data["verifiedFacts"]:
        text = json.dumps(item).lower()
        if not q or q in text:
            print(f"  [{item['id']}] {item['topic']}: {item['fact']}")
            print(f"          Sources: {', '.join(item['citations'])}")

    print("\nOUTDATED / FALSE CLAIMS (DO NOT REPEAT):")
    for item in data["outdatedOrFalseClaims"]:
        text = json.dumps(item).lower()
        if not q or q in text:
            print(f"  [{item['id']}] ({item['status']}) Claim: {item['claim']}")
            print(f"          Truth: {item['truth']}")
            print(f"          Sources: {', '.join(item['citations'])}")

    if not q:
        print("\nNEXT ACTIONS:")
        for i, act in enumerate(data["nextActions"], 1):
            print(f"  {i}. {act}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query ATLAS-6R Shift Handover Black Box")
    parser.add_argument("--query", default="", help="Optional keyword filter")
    args = parser.parse_args()
    print_brief(load_handover(), args.query)