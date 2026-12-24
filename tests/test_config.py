from types import SimpleNamespace

from phase1 import config


def test_get_llm_reads_groq_key_from_streamlit_secrets(monkeypatch):
    created = {}
    llm = object()
    monkeypatch.setattr(config, "os", SimpleNamespace(getenv=lambda _: None))
    monkeypatch.setattr(
        config,
        "st",
        SimpleNamespace(secrets={"GROQ_API_KEY": "streamlit-secret"}),
    )

    def create_llm(**kwargs):
        created.update(kwargs)
        return llm

    monkeypatch.setattr(config, "Groq", create_llm)

    assert config.get_llm() is llm
    assert created == {
        "model": config.LLM_MODEL,
        "api_key": "streamlit-secret",
    }
