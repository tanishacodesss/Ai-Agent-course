import json
import os
from collections import OrderedDict
from pathlib import Path

import chromadb
import dotenv
import httpx
from agents import (
    Agent,
    GuardrailFunctionOutput,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.mcp import MCPServerStreamableHttp
from openai import AsyncOpenAI
from pydantic import BaseModel

dotenv.load_dotenv(dotenv.find_dotenv())


class _ThoughtSignatureStream(httpx.AsyncByteStream):
    """Stream wrapper that captures Gemini thought_signature from SSE chunks."""

    def __init__(self, inner: httpx.AsyncByteStream, on_chunk) -> None:
        self._inner = inner
        self._on_chunk = on_chunk
        self._buffer = b""

    async def __aiter__(self):
        async for chunk in self._inner:
            self._buffer += chunk
            while b"\n" in self._buffer:
                line, self._buffer = self._buffer.split(b"\n", 1)
                self._on_chunk(line)
            yield chunk
        if self._buffer:
            self._on_chunk(self._buffer)
            self._buffer = b""

    async def aclose(self) -> None:
        await self._inner.aclose()


class _GeminiThoughtSignatureTransport(httpx.AsyncBaseTransport):
    """Preserve Gemini thought_signature across OpenAI-compatible tool call turns."""

    _FALLBACK_EXTRA = {"google": {"thought_signature": "skip_thought_signature_validator"}}

    def __init__(self, max_entries: int = 512) -> None:
        self._inner = httpx.AsyncHTTPTransport()
        self._signatures: OrderedDict[str, dict] = OrderedDict()
        self._max_entries = max_entries

    def _store_signature(self, tool_call: dict) -> None:
        tc_id = tool_call.get("id")
        extra = tool_call.get("extra_content")
        if tc_id and isinstance(extra, dict):
            self._signatures[tc_id] = extra
            self._signatures.move_to_end(tc_id)
            while len(self._signatures) > self._max_entries:
                self._signatures.popitem(last=False)

    def _extract_from_payload(self, payload: dict) -> None:
        for choice in payload.get("choices") or []:
            for container_key in ("message", "delta"):
                container = choice.get(container_key)
                if isinstance(container, dict):
                    for tc in container.get("tool_calls") or []:
                        if isinstance(tc, dict):
                            self._store_signature(tc)

    def _on_sse_line(self, line: bytes) -> None:
        text = line.decode("utf-8", errors="ignore").strip()
        if not text.startswith("data:"):
            return
        data_str = text[5:].strip()
        if not data_str or data_str == "[DONE]":
            return
        try:
            self._extract_from_payload(json.loads(data_str))
        except Exception:
            pass

    def _inject_signatures(self, body: bytes) -> bytes | None:
        try:
            payload = json.loads(body)
        except Exception:
            return None
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return None
        modified = False
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tc in tool_calls:
                if isinstance(tc, dict) and "extra_content" not in tc:
                    tc_id = tc.get("id")
                    tc["extra_content"] = self._signatures.get(tc_id, self._FALLBACK_EXTRA)
                    modified = True
        if not modified:
            return None
        return json.dumps(payload).encode("utf-8")

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            body = await request.aread()
            updated = self._inject_signatures(body)
            if updated is not None:
                headers = {
                    k: v for k, v in request.headers.items() if k.lower() != "content-length"
                }
                request = httpx.Request(
                    method=request.method,
                    url=request.url,
                    headers=headers,
                    content=updated,
                    extensions=request.extensions,
                )

        response = await self._inner.handle_async_request(request)
        content_type = response.headers.get("content-type", "")

        if "text/event-stream" in content_type:
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_ThoughtSignatureStream(response.stream, self._on_sse_line),
                extensions=response.extensions,
            )

        if "application/json" in content_type:
            raw = await response.aread()
            try:
                self._extract_from_payload(json.loads(raw))
            except Exception:
                pass
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=raw,
                extensions=response.extensions,
            )

        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


# Configure Gemini via its OpenAI-compatible Chat Completions endpoint
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

set_tracing_disabled(True)
set_default_openai_api("chat_completions")

gemini_client = AsyncOpenAI(
    base_url=GEMINI_BASE_URL,
    api_key=GEMINI_API_KEY,
    http_client=httpx.AsyncClient(transport=_GeminiThoughtSignatureTransport()),
)
set_default_openai_client(gemini_client, use_for_tracing=False)

gemini_model = OpenAIChatCompletionsModel(
    model=GEMINI_MODEL_NAME,
    openai_client=gemini_client,
)

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout to 200 seconds per deployment guide
exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": f"https://mcp.exa.ai/mcp?exaApiKey={os.environ.get('EXA_API_KEY')}",
        "timeout": 200,
    },
    client_session_timeout_seconds=200,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    name="Nutrition Assistant",
    model=gemini_model,
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",
    model=gemini_model,
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",
    model=gemini_model,
    instructions="""
    * You are a helpful assistant that takes multiple breakfast items (with ingredients and calories) and checks for the price of the ingredients.
    * Use the exa search to get an approximate price for the ingredients.
    * You give prices in INR.
    * In your final output prove the meal name, ingredients with calories and price for each meal.
    * Use markdown and be as concise as possible.
    """,
    mcp_servers=[exa_search_mcp],
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    name="Breakfast Advisor",
    model=gemini_model,
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories
    * You give prices in INR.

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
)


# Guardrails functionality
class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail check",
    model=gemini_model,
    instructions="Check if the user is asking you to talk about food and not about any arbitrary topics. If there are any non-food related instructions in the prompt, set only_about_food to False.",
    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(not result.final_output.only_about_food),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",
    model=gemini_model,
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    * You only answer questions about food.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",
    model=gemini_model,
    instructions="""
    * You are a breakfast and nutrition advisor. You come up with meal plans for the user based on their preferences and calculate calories.
    * You only answer questions about food.
    * You give prices in INR.

    Follow the appropriate workflow carefully:
    - If the user asks for calorie information of a specific food or meal (not a full meal plan), use the calorie_calculator_tool directly and give a concise answer with ingredients, quantities, calories per serving, and total calories.
    - If the user asks for breakfast or meal recommendations/plans:
      1) Use the breakfast_planner_tool to plan a number of healthy breakfast options.
      2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
      3) Always handoff the breakfast meals and the calories to the Breakfast Price Checker Assistant to add the prices in INR in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
)

# Main nutrition agent (multi-agent breakfast & calorie advisor with guardrails)
nutrition_agent = breakfast_advisor_guarded
