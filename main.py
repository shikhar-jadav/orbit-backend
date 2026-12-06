import asyncio
import sys

# Reconfigure stdout/stderr for Unicode safety on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from config_manager import RoundRobinProviderManager
from agent import ReActAgent
from tools import AGENT_TOOLS


async def run_query(agent: ReActAgent, query: str) -> None:
    printed_tokens = False
    final_content = ""
    async for event in agent.astream_run(user_query=query):
        event_type = event.get("type")
        data = event.get("data") or {}
        if event_type == "token":
            token = str(data.get("token") or "")
            if token:
                printed_tokens = True
                print(token, end="", flush=True)
        elif event_type == "tool_start":
            print(f"\n[Tool] {data.get('tool', 'tool')} …", flush=True)
        elif event_type == "done":
            final_content = str(data.get("content") or "")
        elif event_type == "error":
            raise RuntimeError(str(data.get("error") or "Agent execution failed."))

    if not printed_tokens and final_content:
        print(final_content, end="")
    print("\n")


async def main() -> None:
    print("\n" + "=" * 75)
    print("Orbit Python ReAct Agent with Multi-Provider Round-Robin")
    print("=" * 75)

    try:
        manager = RoundRobinProviderManager()
        manager.print_summary()
        agent = ReActAgent(
            provider_manager=manager,
            tools=AGENT_TOOLS,
            enable_failover=True,
        )
    except Exception as exc:
        print(f"\nInitialization Error: {exc}")
        print("Check your .env file and provider API keys.")
        sys.exit(1)

    print("\nSelect Mode:")
    print("1. Run automated demo queries")
    print("2. Interactive chat mode")
    print("3. Exit")
    choice = input("\nEnter choice (1/2/3) [default: 1]: ").strip() or "1"

    if choice == "1":
        demo_queries = [
            "What is 125 * 38 + sqrt(144)? Use the calculator tool.",
            "What is the current UTC time?",
            "What is the weather like in Tokyo right now?",
            "Calculate (50 * 4) / 5 and tell me the result.",
        ]
        for index, query in enumerate(demo_queries, start=1):
            print(f"\n{'#' * 75}\nExecution Step {index}/{len(demo_queries)}\n{'#' * 75}")
            try:
                await run_query(agent, query)
            except Exception as exc:
                print(f"Execution failed: {exc}")
    elif choice == "2":
        print("\nEnter 'exit' or 'quit' to stop.\n")
        while True:
            try:
                user_input = input("You: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in {"exit", "quit", "q"}:
                    print("Goodbye!")
                    break
                await run_query(agent, user_input)
            except KeyboardInterrupt:
                print("\nSession interrupted. Exiting.")
                break
            except Exception as exc:
                print(f"Error executing query: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
