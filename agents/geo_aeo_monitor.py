"""
GEO/AEO Monitor Agent

An AI agent that monitors and analyzes brand visibility across AI search engines
(ChatGPT, Claude, Gemini, Grok). It identifies visibility gaps and generates
actionable recommendations for improving AI search presence.

GEO = Generative Engine Optimization
AEO = Answer Engine Optimization

Usage:
    python -m agents.geo_aeo_monitor

    Or programmatically:
        from agents.geo_aeo_monitor import run_geo_monitor
        result = run_geo_monitor()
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

class GeoAeoState(TypedDict):
    """State that flows through the GEO/AEO monitor agent."""
    # Context
    positioning: Optional[dict]
    competitors: Optional[List[dict]]

    # Visibility Data
    visibility_results: Optional[dict]
    content_topics: Optional[List[dict]]
    geo_prompts: Optional[List[dict]]

    # Analysis
    gap_analysis: Optional[str]
    recommendations: Optional[List[dict]]
    priority_actions: Optional[List[str]]

    # Report
    report: Optional[str]


# =============================================================================
# Agent Nodes
# =============================================================================

def load_context(state: GeoAeoState, client: GTMClient) -> dict:
    """Load brand context and competitive data."""
    print("📊 Loading brand context...")

    positioning = client.get_positioning()
    competitors = client.get_competitive_intel()

    print(f"   Loaded positioning and {len(competitors) if isinstance(competitors, list) else 'competitive'} intel")
    return {
        "positioning": positioning,
        "competitors": competitors
    }


def fetch_visibility_data(state: GeoAeoState, client: GTMClient) -> dict:
    """Fetch current visibility data from the platform."""
    print("🔍 Fetching AI visibility data...")

    visibility_results = client.get_visibility_results()
    content_topics = client.get_content_topics()
    geo_prompts = client.get_geo_prompts()

    has_results = visibility_results.get("has_results", False)
    score = visibility_results.get("overall_visibility_score", 0)

    print(f"   Visibility Score: {score:.0%}" if has_results else "   No visibility data yet")
    print(f"   Content Topics: {len(content_topics) if content_topics else 0}")
    print(f"   Tracked Prompts: {len(geo_prompts) if geo_prompts else 0}")

    return {
        "visibility_results": visibility_results,
        "content_topics": content_topics,
        "geo_prompts": geo_prompts
    }


def analyze_gaps(state: GeoAeoState, llm: ChatAnthropic) -> dict:
    """Analyze visibility gaps and identify opportunities."""
    print("🎯 Analyzing visibility gaps...")

    visibility = state.get("visibility_results", {})
    positioning = state.get("positioning", {})
    competitors = state.get("competitors", [])
    content_topics = state.get("content_topics", [])

    # Extract key metrics
    overall_score = visibility.get("overall_visibility_score", 0)
    model_breakdown = visibility.get("model_breakdown", {})
    top_performing = visibility.get("top_performing", [])
    needs_improvement = visibility.get("needs_improvement", [])

    prompt = f"""You are an AI Search Visibility strategist analyzing a brand's presence in AI assistants.

**Brand Positioning:**
{json.dumps(positioning, indent=2)[:1500]}

**Current Visibility Metrics:**
- Overall Visibility Score: {overall_score:.0%}
- Model Breakdown: {json.dumps(model_breakdown, indent=2)}
- Top Performing Queries: {len(top_performing)}
- Needs Improvement: {len(needs_improvement)}

**Prompts Needing Improvement:**
{json.dumps(needs_improvement[:5], indent=2) if needs_improvement else "None identified yet"}

**Known Competitors:**
{json.dumps([c.get('name', c) for c in competitors[:5]] if isinstance(competitors, list) else competitors, indent=2)}

**Identified Content Gaps:**
{json.dumps(content_topics[:5], indent=2) if content_topics else "None identified yet"}

Analyze the visibility gaps:

1. **Overall Assessment**: How visible is this brand in AI search? What's the competitive position?

2. **Model-Specific Insights**: Which AI models show the brand best/worst? Why might this be?

3. **Query Pattern Analysis**: What types of queries is the brand missing from? (product comparison, problem-solution, how-to, etc.)

4. **Competitive Gaps**: Where might competitors be getting mentioned instead?

5. **Root Causes**: What underlying content/SEO issues might be causing low visibility?

Be specific and actionable. Focus on the data available."""

    response = llm.invoke(prompt)
    return {"gap_analysis": response.content}


def generate_recommendations(state: GeoAeoState, llm: ChatAnthropic) -> dict:
    """Generate prioritized recommendations for improving visibility."""
    print("💡 Generating recommendations...")

    gap_analysis = state.get("gap_analysis", "")
    visibility = state.get("visibility_results", {})
    positioning = state.get("positioning", {})
    needs_improvement = visibility.get("needs_improvement", [])

    prompt = f"""Based on this AI visibility gap analysis, generate specific recommendations.

**Gap Analysis:**
{gap_analysis}

**Brand Value Proposition:**
{positioning.get('value_proposition', 'Not specified')}

**Top Queries Needing Improvement:**
{json.dumps(needs_improvement[:10], indent=2) if needs_improvement else "None identified"}

Generate 5-7 specific, actionable recommendations:

For each recommendation provide:
1. **Title**: Clear action (e.g., "Create comparison content for [Topic]")
2. **Category**: content, technical_seo, backlinks, structured_data, brand_authority
3. **Impact**: high, medium, low
4. **Effort**: high, medium, low
5. **Description**: 2-3 sentences on what to do and why
6. **Target Queries**: Which specific queries this will help with

Focus on quick wins (high impact, low effort) first.

Return as JSON array:
[{{"title": "...", "category": "...", "impact": "...", "effort": "...", "description": "...", "target_queries": [...]}}]"""

    response = llm.invoke(prompt)

    # Try to parse JSON from response
    recommendations = []
    try:
        # Find JSON array in response
        content = response.content
        start = content.find("[")
        end = content.rfind("]") + 1
        if start >= 0 and end > start:
            recommendations = json.loads(content[start:end])
    except json.JSONDecodeError:
        # Fallback to text-based recommendations
        recommendations = [{"title": "See analysis", "description": response.content}]

    # Extract priority actions
    priority_actions = [
        r.get("title", "Unknown action")
        for r in recommendations
        if r.get("impact") == "high" and r.get("effort") in ["low", "medium"]
    ][:3]

    return {
        "recommendations": recommendations,
        "priority_actions": priority_actions
    }


def compile_report(state: GeoAeoState, llm: ChatAnthropic) -> dict:
    """Compile final visibility report."""
    print("📝 Compiling report...")

    visibility = state.get("visibility_results", {})
    gap_analysis = state.get("gap_analysis", "")
    recommendations = state.get("recommendations", [])
    priority_actions = state.get("priority_actions", [])

    overall_score = visibility.get("overall_visibility_score", 0)
    model_breakdown = visibility.get("model_breakdown", {})

    prompt = f"""Create an executive summary for an AI Search Visibility Report.

**Current State:**
- Overall Visibility Score: {overall_score:.0%}
- Model Scores: {json.dumps(model_breakdown, indent=2)}

**Gap Analysis Summary:**
{gap_analysis[:1500]}

**Top Recommendations:**
{json.dumps(recommendations[:5], indent=2)}

**Priority Actions:**
{json.dumps(priority_actions, indent=2)}

Write a concise executive summary (3-4 paragraphs) that:
1. States the current visibility position clearly
2. Highlights the biggest opportunities
3. Recommends immediate next steps
4. Provides a forward-looking statement

Use clear, business-focused language. No jargon."""

    response = llm.invoke(prompt)
    return {"report": response.content}


# =============================================================================
# Agent Graph
# =============================================================================

def create_geo_monitor_agent(client: GTMClient, llm: ChatAnthropic):
    """Create the GEO/AEO monitor agent graph."""

    def _load_context(state):
        return load_context(state, client)

    def _fetch_visibility(state):
        return fetch_visibility_data(state, client)

    def _analyze_gaps(state):
        return analyze_gaps(state, llm)

    def _generate_recommendations(state):
        return generate_recommendations(state, llm)

    def _compile_report(state):
        return compile_report(state, llm)

    # Build the graph
    graph = StateGraph(GeoAeoState)

    graph.add_node("load_context", _load_context)
    graph.add_node("fetch_visibility", _fetch_visibility)
    graph.add_node("analyze_gaps", _analyze_gaps)
    graph.add_node("generate_recommendations", _generate_recommendations)
    graph.add_node("compile_report", _compile_report)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "fetch_visibility")
    graph.add_edge("fetch_visibility", "analyze_gaps")
    graph.add_edge("analyze_gaps", "generate_recommendations")
    graph.add_edge("generate_recommendations", "compile_report")
    graph.add_edge("compile_report", END)

    return graph.compile()


# =============================================================================
# Public API
# =============================================================================

def run_geo_monitor(api_key: str = None) -> dict:
    """
    Run the GEO/AEO monitor agent.

    Args:
        api_key: GTM platform API key (defaults to API_KEY env var)

    Returns:
        dict with visibility_results, gap_analysis, recommendations, and report
    """
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("API_KEY environment variable required")

    client = GTMClient(api_key=api_key)
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.3)

    agent = create_geo_monitor_agent(client, llm)

    return agent.invoke({})


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(description="GEO/AEO Monitor Agent")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    print("\n🔍 GEO/AEO Monitor Agent")
    print("   Analyzing AI Search Visibility...\n")

    result = run_geo_monitor()

    if args.json:
        print(json.dumps({
            "visibility_score": result.get("visibility_results", {}).get("overall_visibility_score"),
            "model_breakdown": result.get("visibility_results", {}).get("model_breakdown"),
            "recommendations": result.get("recommendations"),
            "priority_actions": result.get("priority_actions")
        }, indent=2))
    else:
        # Print formatted report
        print("\n" + "="*60)
        print("📊 AI SEARCH VISIBILITY REPORT")
        print("="*60)

        visibility = result.get("visibility_results", {})
        print(f"\nOverall Score: {visibility.get('overall_visibility_score', 0):.0%}")
        print(f"Prompts Tested: {visibility.get('prompts_tested', 0)}")

        model_breakdown = visibility.get("model_breakdown", {})
        if model_breakdown:
            print("\nModel Breakdown:")
            for model, score in model_breakdown.items():
                print(f"   {model}: {score:.0%}")

        print("\n" + "="*60)
        print("🎯 GAP ANALYSIS")
        print("="*60)
        print(result.get("gap_analysis", "No analysis available"))

        print("\n" + "="*60)
        print("💡 RECOMMENDATIONS")
        print("="*60)
        for i, rec in enumerate(result.get("recommendations", [])[:5], 1):
            print(f"\n{i}. {rec.get('title', 'Unknown')}")
            print(f"   Impact: {rec.get('impact', '?')} | Effort: {rec.get('effort', '?')}")
            print(f"   {rec.get('description', '')[:200]}")

        print("\n" + "="*60)
        print("⚡ PRIORITY ACTIONS")
        print("="*60)
        for action in result.get("priority_actions", []):
            print(f"   → {action}")

        print("\n" + "="*60)
        print("📝 EXECUTIVE SUMMARY")
        print("="*60)
        print(result.get("report", "No report generated"))


if __name__ == "__main__":
    main()
