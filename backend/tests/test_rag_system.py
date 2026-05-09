"""
Integration tests for RAGSystem.query().

Mocking strategy:
  - anthropic.Anthropic patched → no real API calls
  - SentenceTransformerEmbeddingFunction patched → no model download; returns 384-dim zero vectors
  - Real ChromaDB in a tempfile.TemporaryDirectory → actual 1.0.15 behavior tested
  - RAGSystem imported INSIDE the patch context so AIGenerator.__init__ picks up the mock
"""
import pytest
import tempfile
from dataclasses import dataclass
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Config stub (avoids loading .env)
# ---------------------------------------------------------------------------

@dataclass
class RagTestConfig:
    ANTHROPIC_API_KEY: str = "test-key"
    ANTHROPIC_MODEL: str = "claude-test"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    MAX_RESULTS: int = 5
    MAX_HISTORY: int = 2
    CHROMA_PATH: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeEmbeddingFunction:
    """
    A ChromaDB 1.0.15-compatible embedding function stub.

    ChromaDB 1.0.15 calls .name() and .is_legacy() during collection
    creation/validation. A plain Python function lacks these, causing
    AttributeError inside validate_embedding_function_conflict_on_get.
    """
    def __call__(self, input):
        return [[0.0] * 384 for _ in input]

    def name(self):
        return "fake-zero-embeddings"

    def is_legacy(self):
        return False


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
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def rag_system():
    """
    Yields (RAGSystem instance, mock Anthropic client).
    Uses a real temp ChromaDB directory so ChromaDB 1.0.15 quirks surface.
    ignore_cleanup_errors=True handles Windows file-locking on chroma.sqlite3.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        config = RagTestConfig(CHROMA_PATH=tmp_dir)

        with patch("ai_generator.anthropic.Anthropic") as MockAnthropicClass, \
             patch(
                 "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction"
             ) as MockEmbFn:

            # Return a proper EmbeddingFunction-compatible instance, not a plain function.
            # ChromaDB 1.0.15 calls .name() and .is_legacy() on the embedding function.
            MockEmbFn.return_value = FakeEmbeddingFunction()
            mock_client = MagicMock()
            MockAnthropicClass.return_value = mock_client

            # Import here so RAGSystem.__init__ runs with patches active
            from rag_system import RAGSystem
            system = RAGSystem(config)

            yield system, mock_client


# ---------------------------------------------------------------------------
# 1. query() return type
# ---------------------------------------------------------------------------

class TestQueryReturnType:

    def test_returns_tuple_of_str_and_list(self, rag_system):
        """Component: rag_system.py:142 (return response, sources)"""
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("General knowledge answer.")
        result = system.query("What is machine learning?")
        assert isinstance(result, tuple)
        assert len(result) == 2
        answer, sources = result
        assert isinstance(answer, str)
        assert isinstance(sources, list)

    def test_answer_matches_api_response(self, rag_system):
        """Component: rag_system.py:124-128, ai_generator.py:88"""
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("This is the answer.")
        answer, _ = system.query("What is AI?")
        assert answer == "This is the answer."


# ---------------------------------------------------------------------------
# 2. Sources are reset after each query
# ---------------------------------------------------------------------------

class TestSourcesReset:

    def test_sources_reset_between_queries(self, rag_system):
        """
        Component: rag_system.py:135 (self.tool_manager.reset_sources())
        Catches: stale sources from previous query leaking into next response.
        """
        system, mock_client = rag_system
        original_reset = system.tool_manager.reset_sources
        call_count = [0]

        def counting_reset():
            call_count[0] += 1
            original_reset()

        system.tool_manager.reset_sources = counting_reset
        mock_client.messages.create.return_value = make_text_response("ans")
        system.query("first query")
        system.query("second query")
        assert call_count[0] == 2

    def test_sources_empty_after_non_tool_query(self, rag_system):
        """Component: rag_system.py:132-135"""
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("Direct answer.")
        _, sources = system.query("general question")
        assert sources == []


# ---------------------------------------------------------------------------
# 3. Session history updated after query
# ---------------------------------------------------------------------------

class TestSessionHistory:

    def test_session_history_updated_after_query(self, rag_system):
        """
        Component: rag_system.py:139 (self.session_manager.add_exchange)
        Catches: add_exchange() not called; conversation context lost.
        """
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("Answer.")
        session_id = system.session_manager.create_session()
        system.query("first question", session_id)
        history = system.session_manager.get_conversation_history(session_id)
        assert history is not None
        assert "first question" in history

    def test_no_history_update_without_session_id(self, rag_system):
        """Component: rag_system.py:138 (if session_id:)"""
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("Answer.")
        call_count = [0]
        original = system.session_manager.add_exchange

        def spy(*args, **kwargs):
            call_count[0] += 1
            return original(*args, **kwargs)

        system.session_manager.add_exchange = spy
        system.query("stateless question", session_id=None)
        assert call_count[0] == 0

    def test_conversation_history_passed_to_ai_on_second_query(self, rag_system):
        """Component: rag_system.py:119-121"""
        system, mock_client = rag_system
        mock_client.messages.create.return_value = make_text_response("Yes.")
        session_id = system.session_manager.create_session()
        system.query("Hello", session_id)
        system.query("Follow-up", session_id)
        second_call_kwargs = mock_client.messages.create.call_args_list[1][1]
        assert "Previous conversation" in second_call_kwargs["system"]


# ---------------------------------------------------------------------------
# 4. Empty vector store: query completes without raising (Suspect #1)
# ---------------------------------------------------------------------------

class TestEmptyVectorStore:
    """
    With an empty ChromaDB collection, ChromaDB 1.0.x raises when n_results >
    collection size. VectorStore.search() has a try-except that should catch it
    and return SearchResults.empty(...). These tests verify the exception
    does NOT escape to rag_system.query().
    """

    def test_empty_collection_does_not_raise(self, rag_system):
        """
        Component: vector_store.py:92-100 (try-except around course_content.query)
        FAILS if: ChromaDB exception escapes VectorStore.search() → propagates → HTTP 500.
        """
        system, mock_client = rag_system
        mock_client.messages.create.side_effect = [
            make_tool_use_response(
                tool_name="search_course_content",
                tool_id="t1",
                tool_input={"query": "machine learning basics"},
            ),
            make_text_response("I couldn't find specific course content on that."),
        ]
        result = system.query("What does the course say about ML?")
        assert isinstance(result, tuple)
        answer, sources = result
        assert isinstance(answer, str)

    def test_empty_collection_returns_string_answer(self, rag_system):
        """Component: search_tools.py:77-83 + rag_system.py:142"""
        system, mock_client = rag_system
        mock_client.messages.create.side_effect = [
            make_tool_use_response(
                tool_name="search_course_content",
                tool_id="t2",
                tool_input={"query": "topic"},
            ),
            make_text_response("No content was found."),
        ]
        answer, _ = system.query("Tell me about the course topics")
        assert answer == "No content was found."


# ---------------------------------------------------------------------------
# 5. Exception propagation (Suspect #2 — documents current known bug)
# ---------------------------------------------------------------------------

class TestExceptionPropagation:
    """
    RAGSystem.query() has NO try-except (rag_system.py:104). Any exception from
    ai_generator.generate_response() propagates to app.py → HTTP 500.

    These tests document the bug. They assert exceptions DO propagate using
    pytest.raises. If someone adds a try-except in query() to swallow exceptions,
    these tests will FAIL — which is intentional: swallowing is the wrong fix.
    The correct fix is a try-except in _handle_tool_execution() itself.
    """

    def test_api_error_on_first_call_propagates(self, rag_system):
        """Component: rag_system.py:124-128 (no guard around generate_response)"""
        system, mock_client = rag_system
        mock_client.messages.create.side_effect = Exception("APIConnectionError: network failure")
        with pytest.raises(Exception, match="APIConnectionError"):
            system.query("What is AI?")

    def test_api_error_on_second_call_propagates(self, rag_system):
        """
        Component: ai_generator.py:135 (second messages.create has no try-except)
        THIS IS THE PRIMARY SUSPECT for 'Query failed'.
        Content questions trigger tool use → second API call → if it raises → HTTP 500.
        """
        system, mock_client = rag_system
        mock_client.messages.create.side_effect = [
            make_tool_use_response(
                tool_name="search_course_content",
                tool_id="t1",
                tool_input={"query": "test"},
            ),
            Exception("Rate limit exceeded"),
        ]
        with pytest.raises(Exception, match="Rate limit exceeded"):
            system.query("What is covered in the course?")
