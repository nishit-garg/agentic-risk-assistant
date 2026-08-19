"""
Market data tools for fetching live financial metrics using yfinance.
"""

from typing import Dict, Any, Optional
import yfinance as yf
from pydantic import BaseModel, Field

from src.risk_assistant.ml.scoring import FinancialMetrics, calculate_fundamental_score, StockScoreResult


class MarketDataOverview(BaseModel):
    """
    Schema summarizing raw market data and quantitative score results.
    """
    ticker: str = Field(..., description="Stock ticker symbol (e.g. AAPL, MSFT)")
    company_name: str = Field(..., description="Full company name")
    current_price: float = Field(..., description="Latest market price in USD")
    metrics: FinancialMetrics = Field(..., description="Extracted fundamental metrics")
    score_result: StockScoreResult = Field(..., description="Computed quantitative score result")


def fetch_stock_financials(ticker: str) -> MarketDataOverview:
    """
    Fetches fundamental financial metrics for a stock ticker from yfinance
    and computes its quantitative stock score.
    """
    ticker_obj = yf.Ticker(ticker.upper())
    info = ticker_obj.info

    # 1. Extract P/E Ratio (fallback to 0.0 if not available/loss-making)
    pe_ratio = float(info.get("trailingPE") or info.get("forwardPE") or 0.0)

    # 2. Extract Revenue Growth (e.g., 0.12 for 12%)
    revenue_growth = float(info.get("revenueGrowth") or 0.0)

    # 3. Extract Debt-to-Equity Ratio
    # yfinance provides debtToEquity as a percentage (e.g. 80.5 means 0.805)
    raw_debt_to_equity = info.get("debtToEquity")
    if raw_debt_to_equity is not None:
        debt_to_equity = float(raw_debt_to_equity) / 100.0
    else:
        debt_to_equity = 1.0  # Default conservative fallback

    # 4. Extract Profit Margin (e.g., 0.25 for 25%)
    profit_margin = float(info.get("profitMargins") or 0.0)

    # 5. Extract Company Metadata
    company_name = str(info.get("longName") or info.get("shortName") or ticker.upper())
    current_price = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0.0)

    # Construct Pydantic FinancialMetrics instance
    financial_metrics = FinancialMetrics(
        pe_ratio=pe_ratio,
        revenue_growth=revenue_growth,
        debt_to_equity=debt_to_equity,
        profit_margin=profit_margin
    )

    # Calculate quantitative rating using our ML scoring engine
    score_result = calculate_fundamental_score(financial_metrics)

    return MarketDataOverview(
        ticker=ticker.upper(),
        company_name=company_name,
        current_price=current_price,
        metrics=financial_metrics,
        score_result=score_result
    )