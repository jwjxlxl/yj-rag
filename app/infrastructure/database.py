"""MySQL 引擎与短生命周期 Session。"""

from sqlalchemy import URL, create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.core.exceptions import DomainError


def create_database(settings: Settings):
    url = URL.create(
        "mysql+pymysql",
        username=settings.mysql_user,
        password=settings.mysql_password.get_secret_value(),
        host=settings.mysql_host,
        port=settings.mysql_port,
        database=settings.mysql_database,
        query={"charset": settings.mysql_charset},
    )
    engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={
            "connect_timeout": settings.mysql_connect_timeout,
            "read_timeout": 30,
            "write_timeout": 30,
        },
    )
    return engine, sessionmaker(engine, expire_on_commit=False)


def check_database(engine, *, require_schema: bool = True):
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    if require_schema:
        from app.models.entities import Base

        inspector = inspect(engine)
        if any(not inspector.has_table(name) for name in Base.metadata.tables):
            raise DomainError("DATABASE_SCHEMA_MISSING", "请先执行 alembic upgrade head", 503)
