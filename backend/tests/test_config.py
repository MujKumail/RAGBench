from pydantic import SecretStr

from app.core.config import Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None: ignore the real .env so these tests are deterministic.
    return Settings(_env_file=None, **overrides)


def test_database_url_escapes_special_characters_in_password() -> None:
    settings = make_settings(postgres_password=SecretStr("p@ss/word:1"))
    url = settings.database_url()
    assert url.password == "p@ss/word:1"
    assert url.drivername == "postgresql+psycopg"
    # The rendered string must not leak the password when logged.
    assert "p@ss" not in url.render_as_string(hide_password=True)


def test_database_url_can_target_test_database() -> None:
    settings = make_settings(postgres_db="ragbench", postgres_test_db="ragbench_test")
    assert settings.database_url().database == "ragbench"
    assert settings.database_url(settings.postgres_test_db).database == "ragbench_test"


def test_cors_origins_parsed_from_comma_separated_string() -> None:
    settings = make_settings(cors_origins=" http://a:1 , http://b:2,, ")
    assert settings.cors_origin_list == ["http://a:1", "http://b:2"]


def test_secrets_are_not_shown_in_repr() -> None:
    settings = make_settings(postgres_password=SecretStr("hunter2"), groq_api_key=SecretStr("gsk_x"))
    assert "hunter2" not in repr(settings)
    assert "gsk_x" not in repr(settings)
