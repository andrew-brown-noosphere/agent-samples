"""
Signals Monitor Agent

An AI agent that monitors market signals across community platforms (Reddit,
GitHub, HackerNews, LinkedIn, Discord) and generates actionable intelligence
briefings for GTM teams.

Usage:
    python -m agents.signals_monitor

    Or programmatically:
        from agents.signals_monitor import run_signals_monitor
        result = run_signals_monitor(days=7)
"""

import os
import json
from typing import TypedDict, Optional, List, Dict, Any
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

from .base import GTMClient

load_dotenv()


# =============================================================================
# Agent State
# =============================================================================

class SignalsState(TypedDict):
    """State that flows through the signals monitor agent."""
    # Config
    days: int
    focus_keywords: Optional[List[str]]

    # Context
    positioning: Optional[dict]
    personas: Optional[List[dict]]

    # Signal Data
    signal_stats: Optional[dict]
    top_signals: Optional[dict]
    signal_summary: Optional[dict]

    # Analysis
    trend_analysis: Optional[str]
    opportunities: Optional[List[dict]]
    threats: Optional[List[dict]]

    # Output
    briefing: Optional[str]


# =============================================================================
# Agent Nodes
# =============================================================================

def load_context(state: SignalsState, client: GTMClient) -> dict:
    """Load brand context for signal analysis."""
    print("📊 Loading brand context...")

    positioning = client.get_positioning()
    personas = client.get_personas()

    print(f"   Loaded positioning and {len(personas)} personas")
    return {
        "positioning": positioning,
        "personas": personas
    }


def fetch_signal_data(state: SignalsState, client: GTMClient) -> dict:
    """Fetch signal data from all platforms."""
    print("📡 Fetching market signals...")

    days = state.get("days", 7)

    signal_stats = client.get_signal_stats()
    top_signals = client.get_top_signals(days=days)
    signal_summary = client.get_signal_summary()

    # Count total signals
    total_signals = sum(signal_stats.values()) if signal_stats else 0
    platforms_active = len([p for p, c in signal_stats.items() if c > 0]) if signal_stats else 0

    print(f"   Total Signals: {total_signals}")
    print(f"   Active Platforms: {platforms_active}")

    return {
        "signal_stats": signal_stats,
        "top_signals": top_signals,
        "signal_summary": signal_summary
    }


def analyze_trends(state: SignalsState, llm: ChatAnthropic) -> dict:
    """Analyze signals for trends and patterns."""
    print("📈 Analyzing trends...")

    top_signals = state.get("top_signals", {})
    signal_summary = state.get("signal_summary", {})
    positioning = state.get("positioning", {})
    personas = state.get("personas", [])
    days = state.get("days", 7)

    # Extract platform signals
    platforms_data = top_signals.get("platforms", {})
    all_signals = []
    for platform, data in platforms_data.items():
        signals = data.get("signals", [])
        for s in signals:
            s["platform"] = platform
            all_signals.append(s)

    prompt = f"""You are a market intelligence analyst reviewing community signals for a B2B company.

**Company Positioning:**
{json.dumps(positioning, indent=2)[:1000]}

**Target Personas:**
{json.dumps([p.get('name', p) for p in personas[:5]], indent=2)}

**Signal Summary (if available):**
{json.dumps(signal_summary, indent=2)[:1500] if signal_summary else "No pre-generated summary"}

**Top Signals from Last {days} Days:**
{json.dumps(all_signals[:15], indent=2)}

Analyze these signals for:

1. **Emerging Trends**: What topics/technologies are gaining traction? What's the community excited about?

2. **Pain Points**: What problems are people discussing? What frustrations are they expressing?

3. **Competitive Mentions**: Are competitors being discussed? In what context?

4. **Sentiment Shifts**: Any notable changes in how topics are being discussed?

5. **Platform Patterns**: Which platforms are most active for relevant discussions?

Be specific and cite actual signals where relevant. Focus on actionable intelligence."""

    response = llm.invoke(prompt)
    return {"trend_analysis": response.content}


def identify_opportunities_threats(state: SignalsState, llm: ChatAnthropic) -> dict:
    """Identify specific opportunities and threats from signals."""
    print("🎯 Identifying opportunities and threats...")

    trend_analysis = state.get("trend_analysis", "")
    top_signals = state.get("top_signals", {})
    positioning = state.get("positioning", {})
    personas = state.get("personas", [])

    # Get signal URLs for reference
    platforms_data = top_signals.get("platforms", {})
    signal_refs = []
    for platform, data in platforms_data.items():
        for s in data.get("signals", [])[:3]:
            signal_refs.append({
                "platform": platform,
                "title": s.get("title", "")[:100],
                "url": s.get("url"),
                "engagement": s.get("upvotes", 0)
            })

    prompt = f"""Based on this trend analysis, identify specific opportunities and threats.

**Trend Analysis:**
{trend_analysis}

**Company Value Proposition:**
{positioning.get('value_proposition', 'Not specified')}

**Signal References:**
{json.dumps(signal_refs[:10], indent=2)}

Generate:

**OPPORTUNITIES** (things to act on):
Return as JSON array with 3-5 opportunities:
[{{"title": "...", "type": "content|engagement|product_feedback|partnership", "signal_source": "platform/url", "action": "specific action to take", "urgency": "high|medium|low"}}]

**THREATS** (things to watch/address):
Return as JSON array with 2-3 threats:
[{{"title": "...", "type": "competitor|sentiment|market_shift|churn_risk", "signal_source": "platform/url", "mitigation": "what to do about it"}}]

Return both as:
{{"opportunities": [...], "threats": [...]}}"""

    response = llm.invoke(prompt)

    # Parse JSON from response
    opportunities = []
    threats = []
    try:
        content = response.content
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(content[start:end])
            opportunities = parsed.get("opportunities", [])
            threats = parsed.get("threats", [])
    except json.JSONDecodeError:
        opportunities = [{"title": "See analysis", "action": trend_analysis}]
        threats = []

    return {
        "opportunities": opportunities,
        "threats": threats
    }


def generate_briefing(state: SignalsState, llm: ChatAnthropic) -> dict:
    """Generate executive briefing from signal analysis."""
    print("📝 Generating briefing...")

    signal_stats = state.get("signal_stats", {})
    trend_analysis = state.get("trend_analysis", "")
    opportunities = state.get("opportunities", [])
    threats = state.get("threats", [])
    days = state.get("days", 7)

    total_signals = sum(signal_stats.values()) if signal_stats else 0

    prompt = f"""Create an executive market signals briefing.

**Signal Coverage:**
- Period: Last {days} days
- Total Signals: {total_signals}
- Platform Breakdown: {json.dumps(signal_stats, indent=2)}

**Trend Analysis:**
{trend_analysis[:2000]}

**Opportunities Identified:**
{json.dumps(opportunities, indent=2)}

**Threats Identified:**
{json.dumps(threats, indent=2)}

Write a concise executive briefing (suitable for a Monday morning leadership meeting) that:

1. **TL;DR** (2-3 sentences): What's the most important thing to know?

2. **Market Pulse**: What's the community talking about this week?

3. **Action Items**: Top 3 things to do based on these signals

4. **Watch List**: What to monitor closely

Keep it punchy and actionable. No fluff. Use bullet points for scannability."""

    response = llm.invoke(prompt)
    return {"briefing": response.content}


# =============================================================================
# Agent Graph
# =============================================================================

def create_signals_monitor_agent(client: GTMClient, llm: ChatAnthropic):
    """Create the signals monitor agent graph."""

    def _load_context(state):
        return load_context(state, client)

    def _fetch_signals(state):
        return fetch_signal_data(state, client)

    def _analyze_trends(state):
        return analyze_trends(state, llm)

    def _identify_opportunities(state):
        return identify_opportunities_threats(state, llm)

    def _generate_briefing(state):
        return generate_briefing(state, llm)

    # Build the graph
    graph = StateGraph(SignalsState)

    graph.add_node("load_context", _load_context)
    graph.add_node("fetch_signals", _fetch_signals)
    graph.add_node("analyze_trends", _analyze_trends)
    graph.add_node("identify_opportunities", _identify_opportunities)
    graph.add_node("generate_briefing", _generate_briefing)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "fetch_signals")
    graph.add_edge("fetch_signals", "analyze_trends")
    graph.add_edge("analyze_trends", "identify_opportunities")
    graph.add_edge("identify_opportunities", "generate_briefing")
    graph.add_edge("generate_briefing", END)

    return graph.compile()


# =============================================================================
# Public API
# =============================================================================

def run_signals_monitor(
    days: int = 7,
    focus_keywords: List[str] = None,
    api_key: str = None
) -> dict:
    """
    Run the signals monitor agent.

    Args:
        days: Number of days to analyze (default 7)
        focus_keywords: Optional keywords to focus on
        api_key: GTM platform API key (defaults to API_KEY env var)

    Returns:
        dict with signal_stats, trend_analysis, opportunities, threats, and briefing
    """
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("API_KEY environment variable required")

    client = GTMClient(api_key=api_key)
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.3)

    agent = create_signals_monitor_agent(client, llm)

    initial_state = {
        "days": days,
        "focus_keywords": focus_keywords
    }

    return agent.invoke(initial_state)


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(description="Signals Monitor Agent")
    parser.add_argument("--days", "-d", type=int, default=7, help="Days to analyze")
    parser.add_argument("--keywords", "-k", nargs="+", help="Focus keywords")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    print(f"\n📡 Signals Monitor Agent")
    print(f"   Analyzing signals from last {args.days} days...\n")

    result = run_signals_monitor(
        days=args.days,
        focus_keywords=args.keywords
    )

    if args.json:
        print(json.dumps({
            "signal_stats": result.get("signal_stats"),
            "opportunities": result.get("opportunities"),
            "threats": result.get("threats"),
            "period_days": args.days
        }, indent=2))
    else:
        # Print formatted briefing
        print("\n" + "="*60)
        print("📡 MARKET SIGNALS BRIEFING")
        print("="*60)

        signal_stats = result.get("signal_stats", {})
        total = sum(signal_stats.values()) if signal_stats else 0
        print(f"\nPeriod: Last {args.days} days")
        print(f"Total Signals: {total}")

        if signal_stats:
            print("\nPlatform Breakdown:")
            for platform, count in sorted(signal_stats.items(), key=lambda x: -x[1]):
                if count > 0:
                    bar = "█" * min(count // 5, 20)
                    print(f"   {platform:12} {count:4} {bar}")

        print("\n" + "="*60)
        print("📈 TREND ANALYSIS")
        print("="*60)
        print(result.get("trend_analysis", "No analysis available"))

        print("\n" + "="*60)
        print("🎯 OPPORTUNITIES")
        print("="*60)
        for i, opp in enumerate(result.get("opportunities", []), 1):
            print(f"\n{i}. {opp.get('title', 'Unknown')}")
            print(f"   Type: {opp.get('type', '?')} | Urgency: {opp.get('urgency', '?')}")
            print(f"   Action: {opp.get('action', '')[:150]}")

        print("\n" + "="*60)
        print("⚠️  THREATS")
        print("="*60)
        for i, threat in enumerate(result.get("threats", []), 1):
            print(f"\n{i}. {threat.get('title', 'Unknown')}")
            print(f"   Type: {threat.get('type', '?')}")
            print(f"   Mitigation: {threat.get('mitigation', '')[:150]}")

        print("\n" + "="*60)
        print("📝 EXECUTIVE BRIEFING")
        print("="*60)
        print(result.get("briefing", "No briefing generated"))


if __name__ == "__main__":
    main()
