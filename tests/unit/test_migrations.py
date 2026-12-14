from io import StringIO
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from app.models.entities import Base


ROOT = Path(__file__).resolve().parents[2]


def test_initial_migration_matches_current_models_and_downgrades():
    engine = create_engine("sqlite:///:memory:")
    config = Config(str(ROOT / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        assert compare_metadata(context, Base.metadata) == []
        assert set(Base.metadata.tables).issubset(inspect(connection).get_table_names())
        command.downgrade(config, "base")
        assert set(inspect(connection).get_table_names()) <= {"alembic_version"}
    engine.dispose()


def test_offline_mysql_sql_has_expected_types_and_never_embeds_password(monkeypatch):
    secret = "not-a-real-password%/@:special"
    monkeypatch.setenv("MYSQL_PASSWORD", secret)
    output = StringIO()
    config = Config(str(ROOT / "alembic.ini"), output_buffer=output)
    command.upgrade(config, "head", sql=True)
    sql = output.getvalue()
    assert "AUTO_INCREMENT" in sql
    assert "LONGTEXT" in sql
    assert "utf8mb4_bin" in sql
    assert "uq_chunk_occurrence" in sql
    assert "location_index" in sql
    assert secret not in sql
