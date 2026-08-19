from langchain_core.messages import HumanMessage
from src.risk_assistant.agents.graph import agent_app

# --- TEST 1: Stock Comparison ---
print("=== TEST 1: Stock Comparison (AAPL vs MSFT) ===")
initial_state_1 = {
    "messages": [HumanMessage(content="Compare Apple (AAPL), ADOBE(ADBE), MU(Micron) and Microsoft (MSFT) stock fundamentals and tell me which is a better buy.")]
}

result_1 = agent_app.invoke(initial_state_1)

print("\n--- Extracted Tickers ---")
print(result_1.get("tickers"))
print("\n--- Extracted Mode ---")
print(result_1.get("mode"))
print("\n--- Generated Comparison Report ---")
print(result_1.get("final_report"))

print("\n" + "="*60 + "\n")