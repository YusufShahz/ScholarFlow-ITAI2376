"""
agent.py
--------
Core LangGraph ReAct agent assembly for ScholarFlow.
Connects the Gemini LLM, external tools, short-term session memory,
RL policy manager, and safety validation layer.
"""

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.rl_policy import RLPolicyManager
from src.safety import validate_input
from src.tools import TOOLS

load_dotenv()


def extract_text(content: Any) -> str:
    """Safely extract plain text from Gemini string or block-list message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def build_agent(model_name: str = "gemini-2.5-flash"):
    """Compile and return the LangGraph ReAct StateGraph with MemorySaver."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. Copy .env.example to .env and set your API key."
        )

    llm = ChatGoogleGenerativeAI(model=model_name).bind_tools(TOOLS)

    def agent_node(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=MemorySaver())


class ScholarFlowRunner:
    """High-level interface for running ScholarFlow with safety, transparency, and RL logging."""

    def __init__(self, model_name: str = "gemini-2.5-flash", rewards_path: str = "rewards.json"):
        self.graph = build_agent(model_name=model_name)
        self.rl_policy = RLPolicyManager(filepath=rewards_path)

    def run(
        self,
        query: str,
        thread_id: str = "session_1",
        rating: Optional[int] = None,
        note: str = "",
        epsilon: float = 0.2,
    ) -> Dict[str, Any]:
        """Execute one full research cycle with safety checks and optional RL reward logging."""
        is_valid, msg = validate_input(query)
        if not is_valid:
            return {"status": "blocked", "message": msg, "tools_called": []}

        strategy_name, strategy_prompt = self.rl_policy.select_strategy(epsilon=epsilon)

        system_msg = SystemMessage(
            content=(
                "You are ScholarFlow, an academic research assistant. Follow these steps in order:\n"
                "1. Call `search_web` to gather real, verifiable sources.\n"
                "2. Call `export_research_report` to save the report and formatted citations "
                "using ONLY the titles and URLs returned by `search_web`.\n"
                "3. Only AFTER calling `export_research_report`, present the final report to the user.\n"
                "Never fabricate URLs or citations. If the user specifies APA or MLA citation format, "
                "treat it strictly as a bibliography style.\n"
                f"Style directive: {strategy_prompt}"
            )
        )

        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(
            {"messages": [system_msg, HumanMessage(content=query)]},
            config=config,
        )

        tools_called: List[str] = [
            tc["name"]
            for m in result["messages"]
            if getattr(m, "tool_calls", None)
            for tc in m.tool_calls
        ]

        final_text = extract_text(result["messages"][-1].content)

        if rating is not None:
            self.rl_policy.record_reward(strategy_name, rating, note)

        return {
            "status": "success",
            "strategy": strategy_name,
            "tools_called": tools_called,
            "response": final_text,
        }
