"""
openclaw — interactive chat using Ollama + Kimi K2 (kimi 2.6 cloud model).

Usage:
    python main.py [--model MODEL] [--host HOST]

Environment variables (via .env):
    OLLAMA_HOST   — Ollama server URL (default: http://localhost:11434)
    OLLAMA_MODEL  — Model name       (default: kimi-k2)
    SYSTEM_PROMPT — System prompt    (default: "You are a helpful assistant.")
"""

import os
import sys
import argparse

from dotenv import load_dotenv
import ollama

load_dotenv()

DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "kimi-k2")
DEFAULT_SYSTEM = os.getenv("SYSTEM_PROMPT", "You are a helpful assistant.")


def build_client(host: str) -> ollama.Client:
    return ollama.Client(host=host)


def chat(client: ollama.Client, model: str, history: list[dict]) -> str:
    response = client.chat(model=model, messages=history)
    return response.message.content


def run(host: str, model: str, system_prompt: str) -> None:
    client = build_client(host)

    print(f"openclaw  |  model: {model}  |  host: {host}")
    print("Type 'quit' or 'exit' to stop.\n")

    history: list[dict] = [{"role": "system", "content": system_prompt}]

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit"}:
            print("Bye.")
            break

        history.append({"role": "user", "content": user_input})

        try:
            reply = chat(client, model, history)
        except ollama.ResponseError as exc:
            print(f"[error] Ollama API error: {exc}", file=sys.stderr)
            history.pop()  # remove the failed user message
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"[error] Unexpected error: {exc}", file=sys.stderr)
            history.pop()
            continue

        history.append({"role": "assistant", "content": reply})
        print(f"Kimi: {reply}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with Kimi K2 via Ollama")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama server URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="System prompt")
    args = parser.parse_args()

    run(host=args.host, model=args.model, system_prompt=args.system)


if __name__ == "__main__":
    main()
