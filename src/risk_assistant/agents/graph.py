from langgraph.constants import START
from langgraph.graph import StateGraph

from risk_assistant.agents.nodes import router_node, market_analyst_node, synthesis_node
from risk_assistant.agents.state import AgentState


def create_agent_graph():
    # 1. Initialize StateGraph with our custom AgentState schema
    workflow = StateGraph(AgentState)

    # 2. Register Node Functions with string identifiers
    workflow.add_node("router", router_node)
    workflow.add_node("market_analyst", market_analyst_node)
    workflow.add_node("synthesis", synthesis_node)

    # 3. Connect Edges (Execution Path)
    # Start at router
    workflow.add_edge(START, "router")
    workflow.add_edge("router", "market_analyst")
    workflow.add_edge("market_analyst", "synthesis")

    # 4. Compile workflow into an executable runnable app
    app = workflow.compile()

    return app

# Pre-compiled agent graph instance ready for import
agent_app = create_agent_graph()


