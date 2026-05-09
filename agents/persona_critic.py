"""
Persona Critic Agent

An AI agent that simulates buyer personas to critique content before publishing.
Each persona reviews the content from their unique perspective, providing feedback
on what resonates and what doesn't.

Usage:
    python -m agents.persona_critic

    Or programmatically:
        from agents.persona_critic import run_persona_critic
        result = run_persona_critic(
            content="Your draft content here...",
            content_type="landing_page"
        )
"""

import os
import json
from typing import TypedDict, Optional, List
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

from .base import GTMClient

load_dotenv()


# =============================================================================
# Agent State
# =============================================================================

class CriticState(TypedDict):
    """State that flows through the persona critic agent."""
    # Input
    content: str
    content_type: str  # landing_page, email, blog_post, ad_copy, pitch_deck
    specific_personas: Optional[List[str]]  # If None, use all personas

    # Context
    personas: Optional[List[dict]]
    positioning: Optional[dict]

    # Output
    critiques: Optional[List[dict]]  # List of {persona, feedback, score, suggestions}
    synthesis: Optional[str]  # Overall summary
    revised_content: Optional[str]  # Optional revised version


# =============================================================================
# Agent Nodes
# =============================================================================

def load_personas(state: CriticState, client: GTMClient) -> dict:
    """Load personas from the GTM platform."""
    print("👥 Loading buyer personas...")

    personas = client.get_personas()
    positioning = client.get_positioning()

    # Filter to specific personas if requested
    if state.get("specific_personas"):
        target_names = [p.lower() for p in state["specific_personas"]]
        personas = [
            p for p in personas
            if any(t in p.get("name", "").lower() for t in target_names)
        ]

    print(f"   Found {len(personas)} personas to simulate")
    return {
        "personas": personas,
        "positioning": positioning
    }


def run_persona_critiques(state: CriticState, llm: ChatAnthropic) -> dict:
    """Have each persona critique the content."""
    print("🎭 Running persona simulations...")

    critiques = []

    for persona in state.get("personas", []):
        persona_name = persona.get("name", "Unknown Persona")
        print(f"   → Simulating: {persona_name}")

        prompt = f"""You are now embodying this buyer persona:

**Name:** {persona_name}
**Role:** {persona.get('role', 'Decision maker')}
**Pain Points:** {json.dumps(persona.get('pain_points', []), indent=2)}
**Goals:** {json.dumps(persona.get('goals', []), indent=2)}
**How they evaluate:** {persona.get('evaluation_criteria', 'Unknown')}
**Common objections:** {json.dumps(persona.get('objections', []), indent=2)}

You're reviewing this {state['content_type']} content:

---
{state['content']}
---

As {persona_name}, provide your honest critique:

1. **First Impression** (1-2 sentences): What's your gut reaction?

2. **Resonance Score** (1-10): How well does this speak to your pain points?

3. **What Works**: List 2-3 specific phrases or elements that resonate with you.

4. **What Doesn't Work**: List 2-3 specific issues from your perspective.

5. **Key Objection**: What's the main reason you might NOT engage with this?

6. **Suggested Improvements**: 2-3 specific changes that would make this more compelling to you.

Be direct, specific, and stay in character. Don't be polite - be honest."""

        response = llm.invoke(prompt)

        critiques.append({
            "persona": persona_name,
            "role": persona.get("role", ""),
            "feedback": response.content,
        })

    return {"critiques": critiques}


def synthesize_feedback(state: CriticState, llm: ChatAnthropic) -> dict:
    """Synthesize all persona feedback into actionable insights."""
    print("📊 Synthesizing feedback...")

    all_feedback = "\n\n---\n\n".join([
        f"**{c['persona']} ({c['role']}):**\n{c['feedback']}"
        for c in state.get("critiques", [])
    ])

    prompt = f"""You're a content strategist reviewing feedback from multiple buyer personas on this {state['content_type']}.

**Original Content:**
{state['content'][:1000]}{"..." if len(state['content']) > 1000 else ""}

**Persona Feedback:**
{all_feedback}

Provide a synthesis:

1. **Consensus Issues**: What problems did multiple personas identify?

2. **Persona-Specific Concerns**: Any critical feedback from specific personas that shouldn't be ignored?

3. **Priority Changes**: Ranked list of 3-5 changes that would have the highest impact.

4. **Risk Assessment**: Which persona(s) are we most at risk of losing with the current content?

5. **Overall Verdict**: Ship as-is / Minor tweaks needed / Major revision required

Be concise and actionable."""

    response = llm.invoke(prompt)
    return {"synthesis": response.content}


def generate_revision(state: CriticState, llm: ChatAnthropic) -> dict:
    """Optionally generate a revised version based on feedback."""
    print("✨ Generating revised content...")

    prompt = f"""Based on the persona feedback, revise this {state['content_type']} content.

**Original:**
{state['content']}

**Synthesis of Feedback:**
{state['synthesis']}

Create a revised version that addresses the key concerns while maintaining the core message.
Only output the revised content, no explanations."""

    response = llm.invoke(prompt)
    return {"revised_content": response.content}


# =============================================================================
# Agent Graph
# =============================================================================

def create_persona_critic_agent(client: GTMClient, llm: ChatAnthropic, include_revision: bool = True):
    """Create the persona critic agent graph."""

    def _load_personas(state):
        return load_personas(state, client)

    def _run_critiques(state):
        return run_persona_critiques(state, llm)

    def _synthesize(state):
        return synthesize_feedback(state, llm)

    def _revise(state):
        return generate_revision(state, llm)

    # Build the graph
    graph = StateGraph(CriticState)

    graph.add_node("load_personas", _load_personas)
    graph.add_node("run_critiques", _run_critiques)
    graph.add_node("synthesize", _synthesize)

    graph.add_edge(START, "load_personas")
    graph.add_edge("load_personas", "run_critiques")
    graph.add_edge("run_critiques", "synthesize")

    if include_revision:
        graph.add_node("revise", _revise)
        graph.add_edge("synthesize", "revise")
        graph.add_edge("revise", END)
    else:
        graph.add_edge("synthesize", END)

    return graph.compile()


# =============================================================================
# Public API
# =============================================================================

def run_persona_critic(
    content: str,
    content_type: str = "landing_page",
    specific_personas: List[str] = None,
    include_revision: bool = True,
    api_key: str = None
) -> dict:
    """
    Run the persona critic agent.

    Args:
        content: The content to critique
        content_type: Type of content (landing_page, email, blog_post, ad_copy, pitch_deck)
        specific_personas: Optional list of persona names to use (defaults to all)
        include_revision: Whether to generate a revised version
        api_key: GTM platform API key (defaults to API_KEY env var)

    Returns:
        dict with critiques, synthesis, and optionally revised_content
    """
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("API_KEY environment variable required")

    client = GTMClient(api_key=api_key)
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.7)

    agent = create_persona_critic_agent(client, llm, include_revision)

    initial_state = {
        "content": content,
        "content_type": content_type,
        "specific_personas": specific_personas
    }

    return agent.invoke(initial_state)


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(description="Persona Critic Agent")
    parser.add_argument("--file", "-f", help="File containing content to critique")
    parser.add_argument("--content", "-c", help="Content string to critique")
    parser.add_argument("--type", "-t", default="landing_page",
                       choices=["landing_page", "email", "blog_post", "ad_copy", "pitch_deck"],
                       help="Content type")
    parser.add_argument("--personas", "-p", nargs="+", help="Specific personas to use")
    parser.add_argument("--no-revision", action="store_true", help="Skip generating revised content")

    args = parser.parse_args()

    # Get content
    if args.file:
        with open(args.file, "r") as f:
            content = f.read()
    elif args.content:
        content = args.content
    else:
        print("Reading content from stdin (Ctrl+D when done):")
        import sys
        content = sys.stdin.read()

    print(f"\n🎭 Persona Critic Agent")
    print(f"   Content Type: {args.type}")
    print(f"   Personas: {', '.join(args.personas) if args.personas else 'All'}")
    print(f"   Content Length: {len(content)} chars\n")

    result = run_persona_critic(
        content=content,
        content_type=args.type,
        specific_personas=args.personas,
        include_revision=not args.no_revision
    )

    # Print results
    print("\n" + "="*60)
    print("🎭 PERSONA CRITIQUES")
    print("="*60)
    for critique in result.get("critiques", []):
        print(f"\n### {critique['persona']} ({critique['role']})")
        print(critique["feedback"])

    print("\n" + "="*60)
    print("📊 SYNTHESIS")
    print("="*60)
    print(result.get("synthesis", "No synthesis generated"))

    if result.get("revised_content"):
        print("\n" + "="*60)
        print("✨ REVISED CONTENT")
        print("="*60)
        print(result["revised_content"])


if __name__ == "__main__":
    main()
