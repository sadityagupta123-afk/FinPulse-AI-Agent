import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import ssl
import asyncio
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# 1. Globally bypass SSL certificate verification for all client requests
# This resolves certificate validation errors in custom environments
orig_create_default_context = ssl.create_default_context

def bypass_ssl_verification(*args, **kwargs):
    context = orig_create_default_context(*args, **kwargs)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context

ssl.create_default_context = bypass_ssl_verification

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from google.adk import Agent
from google.adk.runners import InMemoryRunner
from google.adk.tools import google_search

# 2. Configure Default Model
# Using gemini-2.5-flash as default to prevent quota limits on free-tier keys
MODEL_NAME = os.environ.get("FINPULSE_MODEL", "gemini-2.5-flash")

# 3. Define Output Schemas for Structured Responses
class FinancialNewsSummary(BaseModel):
    headline: str = Field(description="The headline of the news article")
    source: str = Field(description="The source publisher (e.g., Bloomberg, Reuters)")
    summary: str = Field(description="A brief summary of the news story")
    sentiment: str = Field(description="Sentiment assessment: positive, neutral, or negative")

class FinPulseOutput(BaseModel):
    company_name: str = Field(description="Name of the company analyzed")
    ticker: Optional[str] = Field(description="Stock ticker symbol (e.g., AAPL) if found")
    exchange: Optional[str] = Field(description="Stock exchange name (e.g., NASDAQ) if found")
    news_headlines: List[FinancialNewsSummary] = Field(description="List of latest financial news articles and summaries")
    executive_summary: str = Field(description="Overall financial summary and outlook based on findings")
    error_message: Optional[str] = Field(description="Error message if ticker lookup or news search returned empty results")

# 4. Initialize Specialized Sub-agents
# Ticker Agent: Locates stock ticker and exchange
ticker_agent = Agent(
    name="ticker_agent",
    model=MODEL_NAME,
    instruction="""You are a stock ticker search assistant.
Given a company name, find its correct stock ticker symbol (e.g., AAPL for Apple Inc.) and exchange (e.g., NASDAQ).
Use the google_search tool to verify.
Be precise and always state both the ticker symbol and exchange clearly.""",
    tools=[google_search]
)

# News Agent: Gathers live financial news and retrieves/summarizes financial documents
news_agent = Agent(
    name="news_agent",
    model=MODEL_NAME,
    instruction="""You are a financial news assistant.
Given a company name and stock ticker, use the google_search tool to find the latest live financial news, stock price info, and press releases.
Also, search for and summarize recent financial documents (e.g. SEC filings, annual/quarterly reports).
If no search results are found, return an appropriate error message.""",
    tools=[google_search]
)

# Coordinator Agent: Aggregates everything into structured output format
analyst_agent = Agent(
    name="analyst_agent",
    model=MODEL_NAME,
    instruction="""You are FinPulse, an expert AI financial analyst assistant.
Aggregate the provided ticker details and live news summary. 
Format your final output to match the requested structured schema.
If an error occurred or no news was found, report it in the error_message field.""",
    output_schema=FinPulseOutput
)

# 5. Programmatic Multi-Agent Orchestration Flow
async def analyze_company(company_name: str) -> str:
    """
    Run sequential multi-agent loop:
    1. Look up company stock ticker.
    2. Search latest financial news and documents.
    3. Generate structured financial analyst summary.
    """
    # Verify API key is present
    if not os.environ.get("GEMINI_API_KEY"):
        return '{"error_message": "GEMINI_API_KEY environment variable is not configured."}'

    try:
        # Run Ticker Agent
        print(f"[*] Step 1: Querying ticker for '{company_name}'...")
        ticker_runner = InMemoryRunner(agent=ticker_agent)
        ticker_events = await ticker_runner.run_debug(
            f"Find the stock ticker and exchange for: {company_name}"
        )
        ticker_text = ""
        for event in ticker_events:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        ticker_text += part.text
        print(f"[+] Ticker Agent Output:\n{ticker_text}\n")

        # Run News Agent
        print(f"[*] Step 2: Fetching live news & documents for '{company_name}'...")
        news_runner = InMemoryRunner(agent=news_agent)
        news_events = await news_runner.run_debug(
            f"Fetch live financial news, stock price, and summarize recent financial reports/filings for: {company_name} (details: {ticker_text})"
        )
        news_text = ""
        for event in news_events:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        news_text += part.text
        print(f"[+] News Agent Output:\n{news_text}\n")

        # Check for empty search results or error indicators
        if not news_text or "not found" in news_text.lower() or "error" in news_text.lower():
            # Error handling for empty search results
            print("[!] Warning: Empty news search results or error detected.")

        # Run Coordinator Agent
        print(f"[*] Step 3: Generating structured analyst report...")
        analyst_runner = InMemoryRunner(agent=analyst_agent)
        analyst_events = await analyst_runner.run_debug(
            f"Generate the structured FinPulse report for company '{company_name}'.\n"
            f"Ticker Data:\n{ticker_text}\n\n"
            f"Live News & Report Summaries:\n{news_text}"
        )
        final_json = ""
        for event in analyst_events:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        final_json += part.text
        return final_json

    except Exception as e:
        return f'{{"error_message": "An unexpected error occurred during execution: {str(e)}"}}'

# 6. Interactive Command Line execution
if __name__ == "__main__":
    async def cli():
        print("==================================================")
        print("          FinPulse AI Agent (ADK 2.0)             ")
        print(f"Model In Use: {MODEL_NAME}")
        print("==================================================")
        company = input("Enter company name to analyze (e.g. NVIDIA): ").strip()
        if not company:
            print("Company name cannot be empty.")
            return
        
        result_json = await analyze_company(company)
        try:
            import json
            data = json.loads(result_json)
            print("\n" + "="*60)
            print(f"FINANCIAL RESEARCH REPORT: {data.get('company_name', 'N/A')} ({data.get('ticker', 'N/A')})")
            print(f"Exchange: {data.get('exchange', 'N/A')}")
            print("="*60 + "\n")
            
            print("LATEST NEWS & SENTIMENT ANALYSIS:")
            print("-" * 40)
            for idx, news in enumerate(data.get('news_headlines', []), 1):
                sentiment = news.get('sentiment', 'Neutral')
                emoji = "POSITIVE" if sentiment.lower() == "positive" else "NEGATIVE" if sentiment.lower() == "negative" else "NEUTRAL"
                
                print(f"{idx}. {news.get('headline')}")
                print(f"   Source: {news.get('source')} | Sentiment: {emoji}")
                print(f"   Summary: {news.get('summary')}\n")
                
            print("-" * 40)
            print("EXECUTIVE ANALYST SUMMARY:")
            print(data.get('executive_summary', 'No summary available.'))
            print("\n" + "="*60)
        except Exception:
            print("\n------- FINAL REPORT (JSON) -------")
            print(result_json)
            print("-----------------------------------")




    asyncio.run(cli())
