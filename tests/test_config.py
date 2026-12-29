import pytest

from ai_agent.config import load_config

ENV = {"OPENAI_API_KEY": "secret", "OPENAI_MODEL": "some-model"}


def test_reads_values_and_hides_the_key():
    config = load_config(ENV)
    assert (config.openai_api_key, config.openai_model) == ("secret", "some-model")
    assert "secret" not in repr(config)


@pytest.mark.parametrize("missing", ENV)
def test_missing_value_names_the_variable(missing):
    with pytest.raises(ValueError, match=missing):
        load_config({**ENV, missing: ""})
