"""Terminal entry point for CartCare AI."""

import argparse
import json

from agent import run_agent

EXAMPLES = {
    "order": "Order #1043 kab aayega?",
    "policy": "Return window kitni hai?",
    "damage": "Order #1042 damaged aaya. Refund milega?",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CartCare e-commerce support agent")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--question", help="Question to ask the agent")
    parser.add_argument("--demo", choices=tuple(EXAMPLES), help="Run a fixed smoke-test prompt")
    args = parser.parse_args()
    question = args.question or EXAMPLES[args.demo] if args.demo else args.question
    if not question:
        question = input("Ask CartCare: ").strip()
    print(f"Mode: {args.mode.upper()}" + (" (offline demo; not an LLM)" if args.mode == "mock" else " (live LLM)"))
    print(json.dumps(run_agent(question, args.mode).to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
