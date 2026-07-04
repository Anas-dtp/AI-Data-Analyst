import unittest
from unittest.mock import patch

from utils import ai_engine


class DummyResponse:
    def __init__(self, text: str):
        self.choices = [type("Choice", (), {"message": type("Message", (), {"content": text})()})]


class DummyClient:
    def __init__(self):
        self.calls = []

    @property
    def chat(self):
        return type("Chat", (), {"completions": type("Completions", (), {"create": self._create})()})()

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return DummyResponse("ok")


class AIEngineTests(unittest.TestCase):
    def test_call_openai_uses_chat_completions_api(self):
        client = DummyClient()

        with patch.object(ai_engine, "_create_openai_client", return_value=client):
            result = ai_engine._call_openai([{"role": "user", "content": "hi"}], max_tokens=128)

        self.assertEqual(result, "ok")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["model"], ai_engine.OPENAI_MODEL)
        self.assertEqual(client.calls[0]["max_tokens"], 128)

    def test_get_api_key_falls_back_to_env(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            self.assertEqual(ai_engine._get_api_key(), "test-key")


if __name__ == "__main__":
    unittest.main()
