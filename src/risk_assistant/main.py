# Initialize FastAPI app
from fastapi import FastAPI, HTTPException, status
from langchain_core.messages import HumanMessage

from risk_assistant.agents.graph import agent_app
from risk_assistant.config import settings
from risk_assistant.schemas import ResearchResponse, ResearchRequest

app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="Production-grade multi-agent equity research and financial risk analysis platform."
)

@app.get("/", tags=["Health"])
async def health_check():
    """
    Simple health check endpoint to verify server status.
    """
    return {
        "status": "online",
        "app_name": settings.APP_NAME,
        "version": "0.1.0"
    }

@app.post("/api/v1/research", response_model=ResearchResponse, tags=["Agent"])
async def run_equity_research(request: ResearchRequest):
    """
    Triggers the LangGraph multi-agent research workflow.

    Accepts a natural language query, extracts tickers, gathers quantitative market data,
    computes fundamental ratings, and synthesizes a full financial report.
    """
    if not request.prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Prompt cannot be empty."
        )

    try:
        # Prepare initial state input for LangGraph
        initial_state = {
            "messages": [HumanMessage(content=request.prompt)]
        }

        # Execute the compiled LangGraph workflow asynchronously/synchronously
        final_state = agent_app.invoke(initial_state)

        # Extract results from state
        tickers = final_state.get("tickers", [])
        mode = final_state.get("mode", "single_stock")
        report = final_state.get("final_report", "No report was generated.")

        return ResearchResponse(
            status="success",
            mode=mode,
            tickers=tickers,
            report=report
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during agent workflow execution: {str(e)}"
        )