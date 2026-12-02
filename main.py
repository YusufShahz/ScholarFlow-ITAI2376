"""
main.py
-------
Interactive CLI entrypoint for ScholarFlow (ITAI-2376 Capstone Project).
Author: Yusuf Shahzad (Solo Submission)
"""

from src.agent import ScholarFlowRunner


def main():
    print("=" * 60)
    print("  ScholarFlow - Adaptive Research Assistant Agent")
    print("  ITAI-2376 Capstone | Yusuf Shahzad (Solo Submission)")
    print("=" * 60)
    print("Type 'exit' or 'quit' to end the session.\n")

    runner = ScholarFlowRunner()

    while True:
        query = input("\nEnter your research question: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        output = runner.run(query, thread_id="cli_session")

        if output["status"] != "success":
            print(f"\n[{output['status'].upper()}] {output['message']}")
            continue

        print(f"\n[RL Strategy Selected]: {output['strategy']}")
        print(f"[ReAct Tools Called]:   {output['tools_called']}")
        print(f"[Search Providers]:    {output['search_backends']}")
        print(f"[Saved Report]:        {output['file']}")
        print("\n--- RESEARCH REPORT ---\n")
        print(output["response"])

        # Collect Reinforcement Learning reward feedback
        raw_rating = input("\nRate this response (1-5, or press Enter to skip): ").strip()
        if raw_rating.isdigit() and 1 <= int(raw_rating) <= 5:
            note = input("Optional feedback note (e.g., 'more concise'): ").strip()
            runner.rl_policy.record_reward(output["strategy"], int(raw_rating), note)
            print(f"Saved reward ({raw_rating}/5) for '{output['strategy']}' to rewards.json.")


if __name__ == "__main__":
    main()
