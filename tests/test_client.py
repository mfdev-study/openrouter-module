"""Tests for OpenRouter Playground."""

import os
import pytest
from unittest.mock import Mock, patch, mock_open
from pathlib import Path

from openrouter_playground import OpenRouterClient, chat, list_models, list_free_models


class TestOpenRouterClient:
    """Tests for OpenRouterClient class."""

    def test_init_with_api_key(self):
        """Test client initialization with explicit API key."""
        client = OpenRouterClient(api_key="test-key")
        assert client.api_key == "test-key"
        assert client.base_url == "https://openrouter.ai/api/v1"

    def test_init_with_env_var(self, monkeypatch):
        """Test client initialization with environment variable."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
        client = OpenRouterClient()
        assert client.api_key == "env-key"

    def test_init_without_api_key_raises(self, monkeypatch):
        """Test that ValueError is raised when no API key is provided."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API key is required"):
            OpenRouterClient()

    def test_init_custom_base_url(self):
        """Test client initialization with custom base URL."""
        client = OpenRouterClient(api_key="test-key", base_url="https://custom.api/v1")
        assert client.base_url == "https://custom.api/v1"

    @patch("openrouter_playground.client.OpenAI")
    def test_chat_success(self, mock_openai_class):
        """Test successful chat completion."""
        # Setup mock
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        mock_response = Mock()
        mock_choice = Mock()
        mock_message = Mock()
        mock_message.content = "Hello, world!"
        mock_choice.message = mock_message
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        # Execute
        client = OpenRouterClient(api_key="test-key")
        model, content = client.chat("Test prompt", model="test/model")

        # Assert
        assert model == "test/model"
        assert content == "Hello, world!"
        mock_client.chat.completions.create.assert_called_once_with(
            model="test/model",
            messages=[{"role": "user", "content": "Test prompt"}],
        )

    @patch("openrouter_playground.client.OpenAI")
    def test_chat_with_default_model(self, mock_openai_class, monkeypatch):
        """Test chat with default model from environment."""
        monkeypatch.setenv("OPENROUTER_MODEL", "default/model")

        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        mock_response = Mock()
        mock_choice = Mock()
        mock_message = Mock()
        mock_message.content = "Response"
        mock_choice.message = mock_message
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenRouterClient(api_key="test-key")
        model, content = client.chat("Test")

        assert model == "default/model"

    @patch("openrouter_playground.client.OpenAI")
    def test_chat_no_content_raises(self, mock_openai_class):
        """Test that ValueError is raised when no content is received."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        mock_response = Mock()
        mock_choice = Mock()
        mock_message = Mock()
        mock_message.content = None
        mock_choice.message = mock_message
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenRouterClient(api_key="test-key")
        with pytest.raises(ValueError, match="No content received from API"):
            client.chat("Test")

    def test_list_models_from_file(self, tmp_path, monkeypatch):
        """Test listing models from file."""
        models_file = tmp_path / "test_models.txt"
        models_file.write_text("""Free Models (2 total)
============================================================

test/model-1 | 4096
test/model-2 | 8192
""")

        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(api_key="test-key")
        models, total = client.list_models(models_file=str(models_file))

        assert len(models) == 2
        assert total == 2
        assert models[0]["id"] == "test/model-1"
        assert models[0]["ctx"] == "4096"
        assert models[1]["id"] == "test/model-2"
        assert models[1]["ctx"] == "8192"

    def test_list_models_with_pagination(self, tmp_path, monkeypatch):
        """Test model listing pagination."""
        models_file = tmp_path / "test_models.txt"
        models_file.write_text("""Free Models (5 total)
============================================================

model-1 | 4096
model-2 | 4096
model-3 | 4096
model-4 | 4096
model-5 | 4096
""")

        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(api_key="test-key")

        # First page (2 items)
        models, total = client.list_models(
            page=0, per_page=2, models_file=str(models_file)
        )
        assert len(models) == 2
        assert models[0]["id"] == "model-1"
        assert models[1]["id"] == "model-2"

        # Second page (2 items)
        models, total = client.list_models(
            page=1, per_page=2, models_file=str(models_file)
        )
        assert len(models) == 2
        assert models[0]["id"] == "model-3"
        assert models[1]["id"] == "model-4"

    def test_list_models_missing_file(self, tmp_path, monkeypatch):
        """Test listing models when file doesn't exist."""
        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(api_key="test-key")
        models, total = client.list_models(models_file="nonexistent.txt")

        assert models == []
        assert total == 0

    @patch("openrouter_playground.client.OpenAI")
    def test_fetch_and_save_free_models(self, mock_openai_class, tmp_path, monkeypatch):
        """Test fetching and saving free models."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        # Create mock models
        model1 = Mock()
        model1.id = "free/model-1"
        model1.name = "Free Model 1"
        model1.context_length = 4096
        model1.pricing = {"input": "0", "output": "0"}

        model2 = Mock()
        model2.id = "paid/model-1"
        model2.name = "Paid Model 1"
        model2.context_length = 4096
        model2.pricing = {"input": "0.001", "output": "0.002"}

        model3 = Mock()
        model3.id = "free/model-2"
        model3.name = "Free Model 2"
        model3.context_length = 8192
        model3.pricing = {"input": "0", "output": "0"}

        mock_response = Mock()
        mock_response.data = [model1, model2, model3]
        mock_client.models.list.return_value = mock_response

        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(api_key="test-key")
        free_models = client.fetch_and_save_free_models("free_models.txt")

        # Should only return free models
        assert len(free_models) == 2
        assert free_models[0]["id"] == "free/model-1"
        assert free_models[1]["id"] == "free/model-2"

        # Check file was created
        assert (tmp_path / "free_models.txt").exists()
        content = (tmp_path / "free_models.txt").read_text()
        assert "Free Models (2 total)" in content
        assert "free/model-1" in content
        assert "free/model-2" in content
        assert "paid/model-1" not in content

    @patch("openrouter_playground.client.OpenAI")
    def test_fetch_free_models_missing_pricing(
        self, mock_openai_class, tmp_path, monkeypatch
    ):
        """Test fetching models with missing pricing data."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        model = Mock()
        model.id = "test/model"
        model.name = "Test Model"
        model.context_length = None
        model.pricing = None

        mock_response = Mock()
        mock_response.data = [model]
        mock_client.models.list.return_value = mock_response

        monkeypatch.chdir(tmp_path)
        client = OpenRouterClient(api_key="test-key")
        free_models = client.fetch_and_save_free_models("free_models.txt")

        assert len(free_models) == 1
        assert free_models[0]["context_length"] is None


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""

    @patch("openrouter_playground.client.OpenRouterClient")
    def test_chat_function(self, mock_client_class):
        """Test the chat() convenience function."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.chat.return_value = ("test/model", "Response")

        result = chat("Hello", model="test/model", api_key="test-key")

        assert result == ("test/model", "Response")
        mock_client_class.assert_called_once_with(api_key="test-key")
        mock_client.chat.assert_called_once_with("Hello", "test/model")

    def test_list_models_function(self, tmp_path, monkeypatch):
        """Test the list_models() convenience function."""
        models_file = tmp_path / "models.txt"
        models_file.write_text("""Free Models (2 total)
============================================================

model-1 | 4096
model-2 | 8192
""")

        monkeypatch.chdir(tmp_path)
        models, total = list_models(models_file=str(models_file))

        assert total == 2
        assert len(models) == 2

    @patch("openrouter_playground.client.OpenRouterClient")
    def test_list_free_models_function(self, mock_client_class):
        """Test the list_free_models() convenience function."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.fetch_and_save_free_models.return_value = [
            {"id": "free/model-1"},
            {"id": "free/model-2"},
        ]

        result = list_free_models(api_key="test-key")

        assert len(result) == 2
        mock_client_class.assert_called_once_with(api_key="test-key")
        mock_client.fetch_and_save_free_models.assert_called_once()


class TestLoadModelsFromFile:
    """Tests for load_models_from_file function."""

    def test_parses_correctly(self, tmp_path):
        """Test parsing of models file."""
        models_file = tmp_path / "models.txt"
        models_file.write_text("""Free Models (3 total)
============================================================

anthropic/claude-3-opus | 200000
google/gemini-pro | 128000
deepseek/deepseek-chat | 64000
""")

        from openrouter_playground.client import load_models_from_file

        models, total = load_models_from_file(str(models_file))

        assert total == 3
        assert len(models) == 3
        assert models[0] == {"id": "anthropic/claude-3-opus", "ctx": "200000"}
        assert models[1] == {"id": "google/gemini-pro", "ctx": "128000"}
        assert models[2] == {"id": "deepseek/deepseek-chat", "ctx": "64000"}

    def test_handles_missing_context(self, tmp_path):
        """Test handling of models without context info."""
        models_file = tmp_path / "models.txt"
        models_file.write_text("""Free Models (2 total)
============================================================

model-with-ctx | 4096
model-without-ctx
""")

        from openrouter_playground.client import load_models_from_file

        models, total = load_models_from_file(str(models_file))

        assert models[0] == {"id": "model-with-ctx", "ctx": "4096"}
        assert models[1] == {"id": "model-without-ctx", "ctx": "?"}

    def test_file_not_found(self, tmp_path):
        """Test behavior when file doesn't exist."""
        from openrouter_playground.client import load_models_from_file

        models, total = load_models_from_file(str(tmp_path / "nonexistent.txt"))

        assert models == []
        assert total == 0
