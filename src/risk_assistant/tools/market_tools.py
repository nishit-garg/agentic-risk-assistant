"""
Market data tools for fetching live financial metrics using yfinance.
"""

from typing import Dict, Any, Optional
import yfinance as yf
from pydantic import BaseModel, Field

from src.risk_assistant.ml.scoring import FinancialMetrics, calculate_fundamental_score, StockScoreResult
from src.risk_assistant.db.redis_client import get_cached_ticker_data, set_cached_ticker_data


class MarketDataOverview(BaseModel):
    """
    Schema summarizing raw market data and quantitative score results.
    """
    ticker: str = Field(..., description="Stock ticker symbol (e.g. AAPL, MSFT)")
    company_name: str = Field(..., description="Full company name")
    current_price: float = Field(..., description="Latest market price in USD")
    metrics: FinancialMetrics = Field(..., description="Extracted fundamental metrics")
    score_result: StockScoreResult = Field(..., description="Computed quantitative score result")


def fetch_raw_ticker_info(ticker: str) -> Dict[str, Any]:
    """
        Fetches and extracts raw financial metrics from yfinance with Redis caching.
    """
    clean_ticker = ticker.strip().upper()
    cached_data = get_cached_ticker_data(clean_ticker)
    if cached_data:
        return cached_data

    print(f"Fetching live yfinance market data for: {clean_ticker}...")
    try:
        stock = yf.Ticker(clean_ticker)
        info = stock.info

        # Extract P/E ratio
        pe_ratio = float(info.get("trailingPE") or info.get("forwardPE") or 0.0)

        # Extract Revenue Growth
        revenue_growth = float(info.get("revenueGrowth") or 0.0)

        # Extract Debt-to-Equity
        raw_debt = info.get("debtToEquity")
        debt_to_equity = float(raw_debt) / 100.0 if raw_debt is not None else 1.0

        # Extract Profit Margin
        profit_margin = float(info.get("profitMargins") or 0.0)

        # Extract Metadata
        company_name = str(info.get("longName") or info.get("shortName") or clean_ticker)
        current_price = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0.0)

        data = {
            "symbol": clean_ticker,
            "company_name": company_name,
            "current_price": current_price,
            "pe_ratio": pe_ratio,
            "revenue_growth": revenue_growth,
            "debt_to_equity": debt_to_equity,
            "profit_margin": profit_margin,
            "sector": info.get("sector", "Unknown")
        }

        # Cache raw dict in Redis for 15 minutes (900 seconds)
        set_cached_ticker_data(clean_ticker, data, ttl_seconds=900)
        return data
    except Exception as e:
        print(f"Error fetching yfinance data for {clean_ticker}: {e}")
        return {"symbol": clean_ticker, "error": str(e)}


def fetch_stock_financials(ticker: str) -> MarketDataOverview:
    """
    Fetches stock data (via Redis cache or yfinance) and computes
    its quantitative fundamental score.
    """
    raw_data = fetch_raw_ticker_info(ticker)

    if "error" in raw_data:
        raise ValueError(f"Could not retrieve stock data for {ticker}: {raw_data['error']}")

    # Construct Pydantic model from extracted/cached metrics
    financial_metrics = FinancialMetrics(
        pe_ratio=raw_data["pe_ratio"],
        revenue_growth=raw_data["revenue_growth"],
        debt_to_equity=raw_data["debt_to_equity"],
        profit_margin=raw_data["profit_margin"]
    )

    # Compute score using ML engine
    score_result = calculate_fundamental_score(financial_metrics)

    return MarketDataOverview(
        ticker=raw_data["symbol"],
        company_name=raw_data["company_name"],
        current_price=raw_data["current_price"],
        metrics=financial_metrics,
        score_result=score_result
    )