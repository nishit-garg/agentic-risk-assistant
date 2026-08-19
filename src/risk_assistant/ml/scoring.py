"""
Quantitative scoring module for equity research.
Calculates deterministic scores (0-100) based on financial metrics.
"""

from typing import Dict, Any, Tuple
from pydantic import BaseModel, Field


class FinancialMetrics(BaseModel):
    """
    Pydantic schema to validate and enforce incoming financial data types.
    """
    pe_ratio: float = Field(..., description="Price to Earnings Ratio")
    revenue_growth: float = Field(..., description="Year-over-Year Revenue Growth percentage (e.g., 0.15 for 15%)")
    debt_to_equity: float = Field(..., description="Total Debt divided by Total Equity")
    profit_margin: float = Field(..., description="Net Profit Margin percentage (e.g., 0.20 for 20%)")


class StockScoreResult(BaseModel):
    """
    Structured output schema for the scoring calculation.
    """
    score: float = Field(..., ge=0, le=100, description="Overall weighted score between 0 and 100")
    rating: str = Field(..., description="Recommendation rating: BUY, HOLD, or SELL")
    breakdown: Dict[str, float] = Field(..., description="Individual component sub-scores")


def calculate_fundamental_score(metrics: FinancialMetrics) -> StockScoreResult:
    """
    Calculates a quantitative score based on fundamental financial ratios.
    """
    # 1. PE Ratio Score (Benchmark ~ 20.0)
    # Lower or reasonable PE ratio gets higher score
    if metrics.pe_ratio <= 0:
        pe_score = 0.0  # Company is losing money
    elif metrics.pe_ratio < 15.0:
        pe_score = 100.0
    elif metrics.pe_ratio <= 30.0:
        pe_score = 100.0 - ((metrics.pe_ratio - 15.0) * 3.33)
    else:
        pe_score = 20.0

    # 2. Revenue Growth Score (Target >= 15%)
    # Higher revenue growth yields higher score
    rev_score = min(max(metrics.revenue_growth * 500.0, 0.0), 100.0)

    # 3. Debt to Equity Score (Benchmark < 1.5)
    # Lower debt yields higher score
    if metrics.debt_to_equity <= 0.5:
        debt_score = 100.0
    elif metrics.debt_to_equity <= 2.0:
        debt_score = 100.0 - ((metrics.debt_to_equity - 0.5) * 50.0)
    else:
        debt_score = 10.0

    # 4. Profit Margin Score (Target >= 20%)
    margin_score = min(max(metrics.profit_margin * 400.0, 0.0), 100.0)

    # Weighted Average Calculation
    final_score = round(
        (pe_score * 0.30) +
        (rev_score * 0.30) +
        (debt_score * 0.20) +
        (margin_score * 0.20),
        2
    )

    # Assign Recommendation Category
    if final_score >= 70.0:
        rating = "BUY"
    elif final_score >= 45.0:
        rating = "HOLD"
    else:
        rating = "SELL"

    return StockScoreResult(
        score=final_score,
        rating=rating,
        breakdown={
            "pe_score": round(pe_score, 2),
            "rev_growth_score": round(rev_score, 2),
            "debt_score": round(debt_score, 2),
            "profit_margin_score": round(margin_score, 2)
        }
    )