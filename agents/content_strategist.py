"""
Content Strategist Agent

An AI agent that generates on-brand content by leveraging the full
marketing context: personas, messaging framework, and knowledge base.

Usage:
    python -m agents.content_strategist

    Or programmatically:
        from agents.content_strategist import run_content_strategist
        result = run_content_strategist(
            topic="Product launch announcement",
            platform="linkedin",
            target_persona="DevOps Engineer"
        )
"""

import os
import json
from typing import TypedDict, Optional, List, Annotated
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from .base import GTMClient, create_tools

load_dotenv()


# =============================================================================
# Agent State
# =============================================================================

class ContentState(TypedDict):
    """State that flows through the content strategist agent."""
    # Input
    topic: str
    platform: str
    target_persona: Optional[str]
    tone: Optional[str]

    # Context gathered
    messaging_context: Optional[dict]
    persona_context: Optional[dict]
    relevant_content: Optional[List[dict]]

    # Output
    content_draft: Optional[str]
    content_critique: Optional[str]
    final_content: Optional[str]

    # Messages for LLM
    messages: Annotated[list, add_messages]


# =============================================================================
# Agent Nodes
# =============================================================================

def gather_context(state: ContentState, client: GTMClient) -> dict:
    """Gather relevant context from the GTM platform."""
    print("📚 Gathering marketing context...")

    # Get full messaging context
    messaging = client.get_context()

    # Get persona-specific context if target persona specified
    persona_context = None
    if state.get("target_persona"):
        personas = client.get_personas()
        for p in personas:
            if state["target_persona"].lower() in p.get("name", "").lower():
                persona_context = p
                break

    # Search knowledge base for topic-relevant content
    search_results = client.search(
        query=state["topic"],
        top_k=5
    )

    return {
        "messaging_context": messaging,
        "persona_context": persona_context,
        "relevant_content": search_results.get("results", [])
    }


def generate_draft(state: ContentState, llm: ChatAnthropic) -> dict:
    """Generate initial content draft using context."""
    print("✍️ Generating content draft...")

    # Build context for the LLM
    context_parts = []

    if state.get("messaging_context"):
        ctx = state["messaging_context"]
        if ctx.get("positioning"):
            context_parts.append(f"**Brand Positioning:**\n{json.dumps(ctx['positioning'], indent=2)}")
        if ctx.get("messaging"):
            context_parts.append(f"**Messaging Framework:**\n{json.dumps(ctx['messaging'], indent=2)}")

    if state.get("persona_context"):
        context_parts.append(f"**Target Persona:**\n{json.dumps(state['persona_context'], indent=2)}")

    if state.get("relevant_content"):
        snippets = [r.get("content", "")[:500] for r in state["relevant_content"][:3]]
        context_parts.append(f"**Relevant Content from Knowledge Base:**\n" + "\n---\n".join(snippets))

    context_text = "\n\n".join(context_parts)

    # Determine tone
    tone = state.get("tone", "professional")

    prompt = f"""You are a content strategist. Generate {state['platform']} content about the following topic.

**Topic:** {state['topic']}
**Platform:** {state['platform']}
**Tone:** {tone}
{f"**Target Persona:** {state['target_persona']}" if state.get('target_persona') else ""}

Use this brand context to ensure the content is on-brand:

{context_text}

Generate content that:
1. Speaks directly to the target audience's pain points
2. Uses the brand's tone and messaging style
3. Is optimized for {state['platform']}
4. Includes a clear call-to-action

Output only the content, no explanations."""

    response = llm.invoke(prompt)
    return {"content_draft": response.content}


def critique_content(state: ContentState, llm: ChatAnthropic) -> dict:
    """Critique the draft from the persona's perspective."""
    print("🔍 Critiquing from persona perspective...")

    if not state.get("persona_context"):
        return {"content_critique": "No specific persona to critique from."}

    persona = state["persona_context"]

    prompt = f"""You are {persona.get('name', 'a buyer persona')} - {persona.get('role', 'a potential customer')}.

Your characteristics:
- Pain points: {persona.get('pain_points', 'Unknown')}
- Goals: {persona.get('goals', 'Unknown')}
- How you evaluate solutions: {persona.get('evaluation_criteria', 'Unknown')}

Review this content as if you received it:

---
{state['content_draft']}
---

Provide brief, honest feedback:
1. Does this resonate with your pain points?
2. Is the value proposition clear?
3. What would make you engage/click/respond?
4. Any red flags or turn-offs?

Be direct and specific. 2-3 sentences per point."""

    response = llm.invoke(prompt)
    return {"content_critique": response.content}


def refine_content(state: ContentState, llm: ChatAnthropic) -> dict:
    """Refine the content based on critique."""
    print("✨ Refining content...")

    if state.get("content_critique") == "No specific persona to critique from.":
        return {"final_content": state["content_draft"]}

    prompt = f"""Refine this {state['platform']} content based on the persona feedback.

**Original Content:**
{state['content_draft']}

**Persona Feedback:**
{state['content_critique']}

Revise the content to address the feedback while maintaining the brand voice.
Output only the refined content, no explanations."""

    response = llm.invoke(prompt)
    return {"final_content": response.content}


# =============================================================================
# Agent Graph
# =============================================================================

def create_content_strategist_agent(client: GTMClient, llm: ChatAnthropic):
    """Create the content strategist agent graph."""

    # Create node functions with client/llm bound
    def _gather_context(state):
        return gather_context(state, client)

    def _generate_draft(state):
        return generate_draft(state, llm)

    def _critique_content(state):
        return critique_content(state, llm)

    def _refine_content(state):
        return refine_content(state, llm)

    # Build the graph
    graph = StateGraph(ContentState)

    graph.add_node("gather_context", _gather_context)
    graph.add_node("generate_draft", _generate_draft)
    graph.add_node("critique_content", _critique_content)
    graph.add_node("refine_content", _refine_content)

    # Define the flow
    graph.add_edge(START, "gather_context")
    graph.add_edge("gather_context", "generate_draft")
    graph.add_edge("generate_draft", "critique_content")
    graph.add_edge("critique_content", "refine_content")
    graph.add_edge("refine_content", END)

    return graph.compile()


# =============================================================================
# Public API
# =============================================================================

def run_content_strategist(
    topic: str,
    platform: str = "linkedin",
    target_persona: str = None,
    tone: str = "professional",
    api_key: str = None
) -> dict:
    """
    Run the content strategist agent.

    Args:
        topic: What the content should be about
        platform: Target platform (linkedin, twitter, email, blog)
        target_persona: Optional persona name to target
        tone: Desired tone (professional, casual, technical, friendly)
        api_key: GTM platform API key (defaults to API_KEY env var)

    Returns:
        dict with final_content and intermediate states
    """
    # Initialize
    api_key = api_key or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("API_KEY environment variable required")

    client = GTMClient(api_key=api_key)
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.7)

    # Create and run agent
    agent = create_content_strategist_agent(client, llm)

    initial_state = {
        "topic": topic,
        "platform": platform,
        "target_persona": target_persona,
        "tone": tone,
        "messages": []
    }

    result = agent.invoke(initial_state)
    return result


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(description="Content Strategist Agent")
    parser.add_argument("topic", help="Topic for the content")
    parser.add_argument("--platform", "-p", default="linkedin",
                       choices=["linkedin", "twitter", "email", "blog"],
                       help="Target platform")
    parser.add_argument("--persona", "-a", help="Target persona name")
    parser.add_argument("--tone", "-t", default="professional",
                       choices=["professional", "casual", "technical", "friendly"],
                       help="Content tone")

    args = parser.parse_args()

    print(f"\n🎯 Content Strategist Agent")
    print(f"   Topic: {args.topic}")
    print(f"   Platform: {args.platform}")
    print(f"   Persona: {args.persona or 'General'}")
    print(f"   Tone: {args.tone}\n")

    result = run_content_strategist(
        topic=args.topic,
        platform=args.platform,
        target_persona=args.persona,
        tone=args.tone
    )

    print("\n" + "="*60)
    print("📝 FINAL CONTENT")
    print("="*60)
    print(result.get("final_content", result.get("content_draft", "No content generated")))

    if result.get("content_critique") and result["content_critique"] != "No specific persona to critique from.":
        print("\n" + "="*60)
        print("💭 PERSONA FEEDBACK")
        print("="*60)
        print(result["content_critique"])


if __name__ == "__main__":
    main()
