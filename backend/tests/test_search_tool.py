"""
Unit tests for CourseSearchTool.execute() and _format_results().

VectorStore is replaced with MagicMock — no ChromaDB or sentence-transformers loaded.
"""
import pytest
from unittest.mock import MagicMock
from search_tools import CourseSearchTool
from vector_store import SearchResults


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_tool(search_return_value: SearchResults) -> CourseSearchTool:
    mock_store = MagicMock()
    mock_store.search.return_value = search_return_value
    mock_store.get_lesson_link.return_value = "https://example.com/lesson/1"
    return CourseSearchTool(mock_store)


def make_results(documents, metadatas, error=None) -> SearchResults:
    if error:
        return SearchResults.empty(error)
    return SearchResults(
        documents=documents,
        metadata=metadatas,
        distances=[0.1] * len(documents),
    )


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

class TestFormatResults:

    def test_header_contains_course_title_and_lesson_number(self):
        """
        Component: search_tools.py:98-100 (_format_results header string)
        Catches: wrong metadata key names or missing lesson number in header.
        """
        results = make_results(
            documents=["Content about neural networks."],
            metadatas=[{"course_title": "Deep Learning 101", "lesson_number": 3}],
        )
        output = make_tool(results).execute(query="neural networks")
        assert "[Deep Learning 101 - Lesson 3]" in output

    def test_header_without_lesson_number_omits_dash_lesson(self):
        """
        Component: search_tools.py:98-102 (None check on lesson_num)
        """
        results = make_results(
            documents=["Course-level content."],
            metadatas=[{"course_title": "Business Strategy", "lesson_number": None}],
        )
        output = make_tool(results).execute(query="strategy")
        assert "[Business Strategy]" in output
        assert "Lesson" not in output

    def test_document_text_appears_after_header(self):
        """
        Component: search_tools.py:110 (formatted.append)
        """
        results = make_results(
            documents=["Porter's five forces model."],
            metadatas=[{"course_title": "Strategy", "lesson_number": 2}],
        )
        output = make_tool(results).execute(query="competition")
        assert "Porter's five forces model." in output
        header_pos = output.index("[Strategy - Lesson 2]")
        doc_pos = output.index("Porter's five forces model.")
        assert header_pos < doc_pos

    def test_multiple_results_separated_by_double_newline(self):
        """
        Component: search_tools.py:115 ("\\n\\n".join(formatted))
        """
        results = make_results(
            documents=["Content A.", "Content B."],
            metadatas=[
                {"course_title": "Course X", "lesson_number": 1},
                {"course_title": "Course X", "lesson_number": 2},
            ],
        )
        output = make_tool(results).execute(query="anything")
        assert "\n\n" in output
        assert "Content A." in output
        assert "Content B." in output


# ---------------------------------------------------------------------------
# last_sources population
# ---------------------------------------------------------------------------

class TestLastSources:

    def test_last_sources_populated_after_search(self):
        """
        Component: search_tools.py:113 (self.last_sources = sources)
        Catches: _format_results never reached due to early return bug.
        """
        results = make_results(
            documents=["Lesson content."],
            metadatas=[{"course_title": "Finance 101", "lesson_number": 4}],
        )
        tool = make_tool(results)
        tool.execute(query="finance basics")
        assert len(tool.last_sources) == 1
        assert tool.last_sources[0]["name"] == "Finance 101 - Lesson 4"

    def test_last_sources_contains_url_from_get_lesson_link(self):
        """
        Component: search_tools.py:107 (self.store.get_lesson_link(...))
        """
        results = make_results(
            documents=["Content."],
            metadatas=[{"course_title": "ML Course", "lesson_number": 2}],
        )
        mock_store = MagicMock()
        mock_store.search.return_value = results
        mock_store.get_lesson_link.return_value = "https://learn.example.com/ml/2"
        tool = CourseSearchTool(mock_store)
        tool.execute(query="machine learning")
        assert tool.last_sources[0]["url"] == "https://learn.example.com/ml/2"
        mock_store.get_lesson_link.assert_called_once_with("ML Course", 2)

    def test_last_sources_empty_when_no_results(self):
        """
        Component: search_tools.py:77 (results.is_empty() check)
        """
        results = make_results(documents=[], metadatas=[])
        tool = make_tool(results)
        tool.execute(query="anything")
        assert tool.last_sources == []

    def test_last_sources_empty_on_error(self):
        """
        Component: search_tools.py:73 (if results.error: return results.error)
        """
        results = SearchResults.empty("Search error: something failed")
        tool = make_tool(results)
        tool.execute(query="anything")
        assert tool.last_sources == []


# ---------------------------------------------------------------------------
# VectorStore call arguments
# ---------------------------------------------------------------------------

class TestVectorStoreCallArgs:

    def _make_mock_store(self):
        mock_store = MagicMock()
        mock_store.search.return_value = make_results(documents=[], metadatas=[])
        return mock_store

    def test_query_passed_as_keyword_arg(self):
        """Component: search_tools.py:66-70"""
        mock_store = self._make_mock_store()
        CourseSearchTool(mock_store).execute(query="what is gradient descent")
        mock_store.search.assert_called_once_with(
            query="what is gradient descent",
            course_name=None,
            lesson_number=None,
        )

    def test_course_name_passed_when_provided(self):
        """Component: search_tools.py:66-70"""
        mock_store = self._make_mock_store()
        CourseSearchTool(mock_store).execute(query="backpropagation", course_name="Deep Learning")
        mock_store.search.assert_called_once_with(
            query="backpropagation",
            course_name="Deep Learning",
            lesson_number=None,
        )

    def test_lesson_number_passed_when_provided(self):
        """Component: search_tools.py:66-70"""
        mock_store = self._make_mock_store()
        CourseSearchTool(mock_store).execute(query="RNNs", course_name="NLP Course", lesson_number=5)
        mock_store.search.assert_called_once_with(
            query="RNNs",
            course_name="NLP Course",
            lesson_number=5,
        )

    def test_all_none_by_default(self):
        """Component: search_tools.py:52 (function signature defaults)"""
        mock_store = self._make_mock_store()
        CourseSearchTool(mock_store).execute(query="test")
        _, kwargs = mock_store.search.call_args
        assert kwargs["course_name"] is None
        assert kwargs["lesson_number"] is None


# ---------------------------------------------------------------------------
# Error handling: error string returned, never raised
# ---------------------------------------------------------------------------

class TestErrorHandling:

    def test_error_returned_as_string_not_raised(self):
        """
        Component: search_tools.py:73-74
        Catches: error handling uses raise instead of return.
        """
        error_msg = "Search error: collection has no items"
        tool = make_tool(SearchResults.empty(error_msg))
        output = tool.execute(query="some query")
        assert isinstance(output, str)
        assert "Search error" in output

    def test_error_message_is_exact_string_from_results(self):
        """Component: search_tools.py:74"""
        specific_error = "No course found matching 'UNKNOWN_XYZ'"
        tool = make_tool(SearchResults.empty(specific_error))
        output = tool.execute(query="anything")
        assert output == specific_error


# ---------------------------------------------------------------------------
# Empty results messages
# ---------------------------------------------------------------------------

class TestEmptyResults:

    def test_no_results_message_without_filters(self):
        """Component: search_tools.py:77-83"""
        tool = make_tool(make_results(documents=[], metadatas=[]))
        output = tool.execute(query="obscure topic")
        assert output == "No relevant content found."

    def test_no_results_message_with_course_filter(self):
        """
        Component: search_tools.py:78-80
        Catches: filter_info branch not executed; course name absent from message.
        """
        tool = make_tool(make_results(documents=[], metadatas=[]))
        output = tool.execute(query="obscure topic", course_name="Finance 101")
        assert "No relevant content found" in output
        assert "Finance 101" in output
        assert "in course" in output

    def test_no_results_message_with_lesson_filter(self):
        """Component: search_tools.py:81-82"""
        tool = make_tool(make_results(documents=[], metadatas=[]))
        output = tool.execute(query="obscure topic", lesson_number=7)
        assert "No relevant content found" in output
        assert "lesson 7" in output.lower()

    def test_no_results_message_with_both_filters(self):
        """Component: search_tools.py:78-82 (cumulative filter_info)"""
        tool = make_tool(make_results(documents=[], metadatas=[]))
        output = tool.execute(query="topic", course_name="Accounting 201", lesson_number=3)
        assert "Accounting 201" in output
        assert "lesson 3" in output.lower()
