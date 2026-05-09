# Agent Samples

Sample AI agents built on GTM context platforms. These demonstrate patterns for building custom agents that leverage brand context, messaging frameworks, and competitive intelligence.

**Built by [Traction](https://tractionco.io)** - We build custom AI agents for GTM teams.

## Agents

| Agent | Description | Use Case |
|-------|-------------|----------|
| **Content Strategist** | Generates on-brand content for any platform | Marketing teams needing consistent messaging |
| **Persona Critic** | Simulates buyer personas to critique content | Pre-flight content review before publishing |
| **Competitive Brief** | Generates battlecards from competitive intel | Sales enablement, competitive positioning |

## Quick Start

```bash
# Clone the repo
git clone https://github.com/tractionco/agent-samples.git
cd agent-samples

# Set up environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env with your API key

# Run an agent
python -m agents.content_strategist
```

## Configuration

Create a `.env` file:

```bash
# MCP Server URL (get from your GTM platform)
MCP_SERVER_URL=https://mcp.example.io/mcp/sse

# API Key (generate in Settings > API Keys)
API_KEY=vio_xxxxxxxxxxxxxxxxxx

# LLM Provider
ANTHROPIC_API_KEY=sk-ant-xxxxxxxx
```

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Your Agent    │────▶│   MCP Server     │────▶│  GTM Platform   │
│  (LangGraph)    │     │  (Context API)   │     │  (Your Data)    │
└─────────────────┘     └──────────────────┘     └─────────────────┘
        │
        ▼
┌─────────────────┐
│   Claude LLM    │
│  (Reasoning)    │
└─────────────────┘
```

## Available Tools

When connected to an MCP server, agents have access to:

**Context Tools**
- `get_context` - Full marketing context (personas, products, messaging)
- `get_modulated_context` - Context shaped by persona/funnel stage
- `list_streams` - Available context streams

**Messaging Framework**
- `get_personas` - Target buyer personas
- `get_products` - Product definitions
- `get_positioning` - Brand positioning
- `get_messaging` - Messaging framework
- `get_use_cases` - Use case definitions

**Intelligence**
- `search` - Semantic search across knowledge base
- `get_competitive_intel` - Competitor analysis
- `get_signals` - Market signals (Reddit, GitHub, etc.)

**Content Generation**
- `generate_content` - AI-generated content with brand context

## Building Your Own Agent

See [docs/building-agents.md](docs/building-agents.md) for a guide on creating custom agents.

Basic pattern:

```python
from agents.base import GTMClient, create_tools
from langgraph.graph import StateGraph

# Initialize client
client = GTMClient(api_key=os.getenv("API_KEY"))
tools = create_tools(client)

# Define your agent's state and flow
class AgentState(TypedDict):
    context: dict
    task: str
    output: str

# Build the graph
graph = StateGraph(AgentState)
graph.add_node("get_context", get_context_node)
graph.add_node("process", process_node)
graph.add_node("generate", generate_node)
# ... add edges and compile
```

## License

MIT - Use freely for your own agents.

## Contact

**Traction** builds custom AI agents for GTM teams.

- Website: [tractionco.io](https://tractionco.io)
- Email: hello@tractionco.io
