"""
Base client and tools for GTM context platform integration.

This module provides:
- GTMClient: HTTP client for the GTM platform API
- Tool definitions for use with LangChain/LangGraph agents
"""

import os
import httpx
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
from langchain_core.tools import tool


@dataclass
class GTMClient:
    """
    Client for GTM context platform API.

    Usage:
        client = GTMClient(api_key="vio_xxx")
        context = client.get_context()
        personas = client.get_personas()
    """
    api_key: str
    base_url: str = None

    def __post_init__(self):
        if not self.base_url:
            self.base_url = os.getenv("API_BASE_URL", "https://pmm.voyant.io")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=30.0
        )

    def _get(self, path: str, params: dict = None) -> dict:
        """Make GET request to API."""
        response = self._client.get(path, params=params)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, data: dict = None) -> dict:
        """Make POST request to API."""
        response = self._client.post(path, json=data)
        response.raise_for_status()
        return response.json()

    # =========================================================================
    # Context Methods
    # =========================================================================

    def get_context(self) -> dict:
        """Get full marketing context (personas, products, messaging, positioning)."""
        return self._get("/api/messaging-framework/full-context")

    def get_modulated_context(
        self,
        persona_id: str = None,
        funnel_stage: str = None,
        streams: List[str] = None,
        token_limit: int = None
    ) -> dict:
        """Get context shaped by persona and/or funnel stage."""
        params = {}
        if persona_id:
            params["persona_id"] = persona_id
        if funnel_stage:
            params["funnel_stage"] = funnel_stage
        if streams:
            params["streams"] = ",".join(streams)
        if token_limit:
            params["token_limit"] = token_limit
        return self._get("/api/context/modulated", params=params)

    def list_streams(self) -> List[dict]:
        """List available context streams."""
        return self._get("/api/context-intelligence/streams")

    # =========================================================================
    # Messaging Framework Methods
    # =========================================================================

    def get_personas(self) -> List[dict]:
        """Get all target buyer personas."""
        return self._get("/api/messaging-framework/personas")

    def get_products(self) -> List[dict]:
        """Get all products."""
        return self._get("/api/messaging-framework/products")

    def get_positioning(self) -> dict:
        """Get brand positioning framework."""
        return self._get("/api/messaging-framework/positioning")

    def get_messaging(self) -> dict:
        """Get messaging framework (elevator pitch, headlines, tone)."""
        return self._get("/api/messaging-framework/messaging")

    def get_use_cases(self) -> List[dict]:
        """Get use case definitions."""
        return self._get("/api/messaging-framework/use-cases")

    def get_industries(self) -> List[dict]:
        """Get target industries."""
        return self._get("/api/messaging-framework/industries")

    def get_testimonials(self, featured_only: bool = False) -> List[dict]:
        """Get customer testimonials."""
        if featured_only:
            return self._get("/api/messaging-framework/testimonials/featured")
        return self._get("/api/messaging-framework/testimonials")

    # =========================================================================
    # Search & RAG Methods
    # =========================================================================

    def search(
        self,
        query: str,
        strategy: str = "hybrid",
        top_k: int = 10,
        domain: str = None,
        content_type: str = None
    ) -> dict:
        """Semantic search across knowledge base."""
        data = {
            "query": query,
            "strategy": strategy,
            "top_k": top_k
        }
        if domain:
            data["domain"] = domain
        if content_type:
            data["content_type"] = content_type
        return self._post("/api/rag/search", data=data)

    def generate_content(
        self,
        query: str,
        platform: str,
        tone: str,
        persona_id: str = None,
        use_messaging_context: bool = True
    ) -> dict:
        """Generate content using RAG and messaging context."""
        data = {
            "query": query,
            "platform": platform,
            "tone": tone,
            "use_gypsum_context": use_messaging_context,
            "strategy": "hybrid",
            "top_k": 5
        }
        if persona_id:
            data["persona_id"] = persona_id
        return self._post("/api/rag/generate-with-gypsum", data=data)

    # =========================================================================
    # Intelligence Methods
    # =========================================================================

    def get_competitive_intel(self, competitor_id: str = None) -> dict:
        """Get competitive intelligence data."""
        if competitor_id:
            return self._get(f"/api/competitive-intel/competitors/{competitor_id}")
        return self._get("/api/competitive-intel/competitors")

    def get_signals(
        self,
        source: str = "all",
        days: int = 7,
        limit: int = 20
    ) -> List[dict]:
        """Get market signals from various sources."""
        params = {"days": days, "limit": limit}
        if source != "all":
            params["source"] = source
        return self._get("/api/signals", params=params)


# =============================================================================
# LangChain Tool Definitions
# =============================================================================

def create_tools(client: GTMClient) -> List:
    """
    Create LangChain tools that wrap the GTM client.

    Usage:
        client = GTMClient(api_key="vio_xxx")
        tools = create_tools(client)
        # Use tools with LangGraph agent
    """

    @tool
    def get_context() -> dict:
        """Get full marketing context including personas, products, messaging, and positioning."""
        return client.get_context()

    @tool
    def get_personas() -> List[dict]:
        """Get all target buyer personas with their pain points, goals, and characteristics."""
        return client.get_personas()

    @tool
    def get_products() -> List[dict]:
        """Get all products with their features, benefits, and positioning."""
        return client.get_products()

    @tool
    def get_positioning() -> dict:
        """Get brand positioning framework including value proposition and differentiators."""
        return client.get_positioning()

    @tool
    def get_messaging() -> dict:
        """Get messaging framework including elevator pitch, headlines, and tone guidelines."""
        return client.get_messaging()

    @tool
    def search_knowledge_base(query: str, top_k: int = 5) -> dict:
        """
        Search the knowledge base for relevant content.

        Args:
            query: What to search for
            top_k: Number of results to return (default 5)
        """
        return client.search(query=query, top_k=top_k)

    @tool
    def get_competitive_intel() -> dict:
        """Get competitive intelligence including competitor analysis and battlecard data."""
        return client.get_competitive_intel()

    @tool
    def get_market_signals(source: str = "all", days: int = 7) -> List[dict]:
        """
        Get market signals from community sources.

        Args:
            source: Filter by source (github, reddit, hackernews, discord, all)
            days: Number of days to look back (default 7)
        """
        return client.get_signals(source=source, days=days)

    @tool
    def generate_content(query: str, platform: str, tone: str) -> dict:
        """
        Generate content using the brand's context and messaging framework.

        Args:
            query: Topic or prompt for content generation
            platform: Target platform (linkedin, twitter, email, blog)
            tone: Desired tone (professional, casual, technical, friendly)
        """
        return client.generate_content(query=query, platform=platform, tone=tone)

    @tool
    def get_use_cases() -> List[dict]:
        """Get use case definitions with target personas and value propositions."""
        return client.get_use_cases()

    return [
        get_context,
        get_personas,
        get_products,
        get_positioning,
        get_messaging,
        search_knowledge_base,
        get_competitive_intel,
        get_market_signals,
        generate_content,
        get_use_cases
    ]
