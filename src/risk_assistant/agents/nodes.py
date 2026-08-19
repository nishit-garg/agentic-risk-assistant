"""
Agent nodes representing discrete tasks in the LangGraph workflow.
"""

import json
from typing import Dict, Any, List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from src.risk_assistant.agents.state import AgentState
from src.risk_assistant.tools.market_tools import fetch_stock_financials, MarketDataOverview

# 2. LOAD ENVIRONMENT VARIABLES FROM .env BEFORE INITIALIZING LLM
load_dotenv()

# Initialize OpenAI Chat Model (reads OPENAI_API_KEY from .env)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)


def router_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes the latest user message to extract tickers and determine
    if the request is for a single stock or a comparison.
    """
    user_message = state["messages"][-1].content

    system_prompt = """
    You are an intent extraction assistant for a financial platform.
    Analyze the user prompt and extract:
    1. 'tickers': A list of upper-case stock ticker symbols (e.g., ["AAPL"] or ["AAPL", "MSFT"]).
    2. 'mode': Either "compare_stocks" if 2 or more stocks are mentioned, or "single_stock" if only 1 is mentioned.

    Respond ONLY in valid raw JSON with this exact schema:
    {
      "tickers": ["AAPL", "MSFT"],
      "mode": "compare_stocks"
    }
    """

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    try:
        data = json.loads(response.content.strip())
        tickers = [t.upper() for t in data.get("tickers", [])]
        mode = data.get("mode", "single_stock")
    except Exception:
        tickers = ["AAPL"]  # Safe fallback
        mode = "single_stock"

    return {
        "tickers": tickers,
        "mode": mode
    }


def market_analyst_node(state: AgentState) -> Dict[str, Any]:
    """
    Fetches real quantitative financial metrics for all extracted tickers.
    """
    tickers = state.get("tickers", [])
    fetched_data: Dict[str, MarketDataOverview] = {}

    for ticker in tickers:
        try:
            overview = fetch_stock_financials(ticker)
            fetched_data[ticker] = overview
        except Exception as e:
            print(f"Error fetching data for {ticker}: {e}")

    return {"market_data": fetched_data}


def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    Synthesizes market data into a clear financial research report with ratings.
    Handles both single-stock analysis and side-by-side stock comparisons.
    """
    mode = state.get("mode", "single_stock")
    market_data = state.get("market_data", {})

    # Construct prompt data summary
    data_summary = ""
    for ticker, overview in market_data.items():
        data_summary += f"""
        Company: {overview.company_name} ({overview.ticker})
        Price: ${overview.current_price}
        P/E Ratio: {overview.metrics.pe_ratio}
        Revenue Growth (YoY): {overview.metrics.revenue_growth * 100:.2f}%
        Debt to Equity: {overview.metrics.debt_to_equity:.2f}
        Profit Margin: {overview.metrics.profit_margin * 100:.2f}%
        Calculated Score: {overview.score_result.score}/100
        Quantitative Rating: {overview.score_result.rating}
        Score Breakdown: {overview.score_result.breakdown}
        --------------------------------------------------
        """

    if mode == "compare_stocks":
        system_prompt = """
        You are a Senior Financial Analyst. Synthesize the provided data for multiple companies into a structured side-by-side comparison report.

        Requirements:
        1. Include a clear Markdown comparison table summarizing key metrics, scores, and ratings.
        2. Highlight which stock represents the stronger fundamental investment and why.
        3. Explain key trade-offs (e.g., Growth vs. Valuation vs. Debt risk).
        4.  Other than this, provide a decription of the terms like p/e at the end.
        5. End with a prominent mandatory compliance disclaimer stating this is AI-generated for educational purposes.
        """
    else:
        system_prompt = """
        You are a Senior Financial Analyst. Synthesize the provided market data into an executive stock research summary.

        Requirements:
        1. Present key financial metrics cleanly.
        2. Explain the rationale behind the calculated BUY / HOLD / SELL rating.
        3. Discuss valuation, financial health, and growth outlook.
        4. Other than this, provide a decription of the terms like p/e at the end.
        5. End with a prominent mandatory compliance disclaimer stating this is AI-generated for educational purposes.
        """

    user_prompt = f"Analyze the following retrieved market data and build the final research report:\n\n{data_summary}."

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    report = response.content

    return {
        "final_report": report,
        "messages": [AIMessage(content=report)]
    }