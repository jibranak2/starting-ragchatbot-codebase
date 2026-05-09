"""
Unit tests for AIGenerator.generate_response() and _handle_tool_execution().

anthropic.Anthropic is patched at ai_generator.anthropic.Anthropic — the name
where it is used — so AIGenerator.__init__ receives the mock client.
No real API calls are made.
"""
import pytest
from unittest.mock import MagicMock, patch
from ai_generator import AIGenerator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_client():
    """Yield a mock Anthropic client; patch the class so AIGenerator gets it."""
    with patch("ai_generator.anthropic.Anthropic") as MockClass:
        client = MagicMock()
        MockClass.return_value = client
        yield client


def make_generator(mock_client) -> AIGenerator:
    gen = AIGenerator(api_key="test-key", model="claude-test-model")
    gen.client = mock_client
    return gen


def make_text_response(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [block]
    return resp


def make_tool_use_response(tool_name: str, tool_id: str, tool_input: dict) -> MagicMock:
    block = MagicMock()
    block.type = "tool_use"
    block.id = tool_id
    block.name = tool_name
    block.input = tool_input
    resp = MagicMock()
    resp.stop_reason = "tool_use"
    resp.content = [block]
    return resp


# ---------------------------------------------------------------------------
# 1. Direct text response (stop_reason == "end_turn")
# ---------------------------------------------------------------------------

class TestDirectTextResponse:

    def test_direct_text_returned_correctly(self, mock_client):
        """
        Component: ai_generator.py:88 (return response.content[0].text)
        Catches: returning the raw content block object instead of .text
        """
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("The capital of France is Paris.")
        assert gen.generate_response(query="What is the capital of France?") == "The capital of France is Paris."

    def test_only_one_api_call_when_no_tool_use(self, mock_client):
        """Component: ai_generator.py:84-88"""
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("42")
        gen.generate_response(query="What is 6 times 7?")
        assert mock_client.messages.create.call_count == 1

    def test_generate_response_without_tools_arg(self, mock_client):
        """
        Component: ai_generator.py:76-78 (if tools: api_params["tools"] = ...)
        Catches: tools always injected even when tools=None.
        """
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("Hi")
        gen.generate_response(query="Hello")
        _, call_kwargs = mock_client.messages.create.call_args
        assert "tools" not in call_kwargs


# ---------------------------------------------------------------------------
# 2. Tool execution: tool_manager.execute_tool() called correctly
# ---------------------------------------------------------------------------

class TestToolExecution:

    def test_execute_tool_called_with_tool_name_and_input(self, mock_client):
        """
        Component: ai_generator.py:112-115 (_handle_tool_execution)
        Catches: wrong tool name or missing/wrong kwargs from **block.input unpacking.
        """
        gen = make_generator(mock_client)
        mock_client.messages.create.side_effect = [
            make_tool_use_response(
                tool_name="search_course_content",
                tool_id="tool_abc123",
                tool_input={"query": "gradient descent", "course_name": "ML 101"},
            ),
            make_text_response("Gradient descent minimizes loss."),
        ]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "Found: gradient descent content."
        gen.generate_response(
            query="Explain gradient descent",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tm,
        )
        mock_tm.execute_tool.assert_called_once_with(
            "search_course_content",
            query="gradient descent",
            course_name="ML 101",
        )

    def test_tool_use_response_triggers_two_api_calls(self, mock_client):
        """Component: ai_generator.py:81 and ai_generator.py:135"""
        gen = make_generator(mock_client)
        mock_client.messages.create.side_effect = [
            make_tool_use_response("search_course_content", "tid1", {"query": "test"}),
            make_text_response("Final answer."),
        ]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "tool output"
        gen.generate_response(query="test", tools=[{}], tool_manager=mock_tm)
        assert mock_client.messages.create.call_count == 2

    def test_final_answer_from_second_call_returned(self, mock_client):
        """Component: ai_generator.py:136 (return final_response.content[0].text)"""
        gen = make_generator(mock_client)
        mock_client.messages.create.side_effect = [
            make_tool_use_response("search_course_content", "tid1", {"query": "q"}),
            make_text_response("The answer from tool context."),
        ]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "search result"
        result = gen.generate_response(query="q", tools=[{}], tool_manager=mock_tm)
        assert result == "The answer from tool context."


# ---------------------------------------------------------------------------
# 3. Tool result message structure in the follow-up call
# ---------------------------------------------------------------------------

class TestToolResultMessageStructure:

    def test_tool_result_message_structure(self, mock_client):
        """
        Component: ai_generator.py:117-121 (tool_results.append dict)
        Catches: missing tool_use_id, wrong type key, or wrong content → Anthropic 400
        on the second API call → unhandled exception → HTTP 500.
        THIS IS THE PRIMARY SUSPECT for the 'Query failed' bug.
        """
        gen = make_generator(mock_client)
        mock_client.messages.create.side_effect = [
            make_tool_use_response(
                tool_name="search_course_content",
                tool_id="unique-tool-id-xyz",
                tool_input={"query": "intro"},
            ),
            make_text_response("Done."),
        ]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "search results text"
        gen.generate_response(
            query="what is intro",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tm,
        )
        second_call_kwargs = mock_client.messages.create.call_args_list[1][1]
        messages = second_call_kwargs["messages"]
        tool_result_message = messages[-1]
        assert tool_result_message["role"] == "user"
        tool_results = tool_result_message["content"]
        assert isinstance(tool_results, list)
        assert len(tool_results) == 1
        tr = tool_results[0]
        assert tr["type"] == "tool_result"
        assert tr["tool_use_id"] == "unique-tool-id-xyz"
        assert tr["content"] == "search results text"

    def test_assistant_message_inserted_before_tool_result(self, mock_client):
        """
        Component: ai_generator.py:106 (messages.append assistant role)
        The second call messages must be: [user_query, assistant_tool_use, user_tool_result]
        """
        gen = make_generator(mock_client)
        first_resp = make_tool_use_response("search_course_content", "tid", {"query": "q"})
        mock_client.messages.create.side_effect = [first_resp, make_text_response("ans")]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "result"
        gen.generate_response(query="q", tools=[{}], tool_manager=mock_tm)
        messages = mock_client.messages.create.call_args_list[1][1]["messages"]
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "q"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == first_resp.content
        assert messages[2]["role"] == "user"


# ---------------------------------------------------------------------------
# 4. Second API call has no tools parameter
# ---------------------------------------------------------------------------

class TestSecondCallHasNoTools:
    """
    Component: ai_generator.py:128-133 (final_params construction)
    Catches: tools passed to second call → Claude loops or behaves unexpectedly.
    """

    def test_second_api_call_has_no_tools_parameter(self, mock_client):
        gen = make_generator(mock_client)
        mock_client.messages.create.side_effect = [
            make_tool_use_response("search_course_content", "t1", {"query": "q"}),
            make_text_response("final"),
        ]
        mock_tm = MagicMock()
        mock_tm.execute_tool.return_value = "result"
        gen.generate_response(
            query="q",
            tools=[{"name": "search_course_content"}],
            tool_manager=mock_tm,
        )
        second_call_kwargs = mock_client.messages.create.call_args_list[1][1]
        assert "tools" not in second_call_kwargs
        assert "tool_choice" not in second_call_kwargs


# ---------------------------------------------------------------------------
# 5. Conversation history appended to system prompt
# ---------------------------------------------------------------------------

class TestConversationHistory:

    def test_history_appended_to_system_prompt(self, mock_client):
        """
        Component: ai_generator.py:62-66
        Catches: history silently ignored; multi-turn chat broken.
        """
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("OK")
        gen.generate_response(
            query="follow-up question",
            conversation_history="User: Hello\nAssistant: Hi there",
        )
        _, call_kwargs = mock_client.messages.create.call_args
        system = call_kwargs["system"]
        assert "Previous conversation:" in system
        assert "User: Hello" in system
        assert "Hi there" in system

    def test_no_history_uses_plain_system_prompt(self, mock_client):
        """Component: ai_generator.py:63-66"""
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("OK")
        gen.generate_response(query="first question")
        _, call_kwargs = mock_client.messages.create.call_args
        assert "Previous conversation:" not in call_kwargs["system"]
        assert call_kwargs["system"] == AIGenerator.SYSTEM_PROMPT

    def test_empty_string_history_treated_as_falsy(self, mock_client):
        """Component: ai_generator.py:63-66 (truthiness check on conversation_history)"""
        gen = make_generator(mock_client)
        mock_client.messages.create.return_value = make_text_response("OK")
        gen.generate_response(query="q", conversation_history="")
        _, call_kwargs = mock_client.messages.create.call_args
        assert "Previous conversation:" not in call_kwargs["system"]
