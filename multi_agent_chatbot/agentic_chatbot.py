import asyncio
import os

import chainlit as cl
import dotenv
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv(dotenv.find_dotenv())

from nutrition_agent import exa_search_mcp, nutrition_agent  # noqa: E402

_mcp_lock = asyncio.Lock()
_mcp_connected = False


@cl.on_chat_start
async def on_chat_start():
    global _mcp_connected
    session_id = cl.user_session.get("id") or "conversation_history"
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)

    async with _mcp_lock:
        if not _mcp_connected:
            await exa_search_mcp.connect()
            _mcp_connected = True


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    result = Runner.run_streamed(
        nutrition_agent,
        message.content,
        session=session,
    )

    msg = cl.Message(content="")
    try:
        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {event.data.item.name} with args: {event.data.item.arguments}"
                    )

        await msg.update()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I am focused exclusively on food, nutrition, and breakfast advice, so I cannot assist with non-food topics."
        ).send()
    except Exception as exc:
        print(f"Error handling message: {exc}")
        await cl.Message(
            content="Sorry, I ran into an issue processing your request. Please try again."
        ).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    else:
        return None
