"""CLI: python main.py "What is 12 * (3 + 4)?" """
import sys

from agent.graph import ask

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is 12 * (3 + 4)?"
    print(ask(question))
