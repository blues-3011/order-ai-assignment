import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)


def normalize_database_url(raw_url: str) -> str:
    """Chuẩn hóa URL kết nối sang postgresql+psycopg2:// cho SQLAlchemy."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg2://" + url[len("postgresql://") :]

    if (":6543" in url or "supabase" in url) and "sslmode=" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}sslmode=require"
    return url


raw_db_url = os.getenv("DATABASE_URL", "").strip()

if raw_db_url:
    DATABASE_URL = normalize_database_url(raw_db_url)
else:
    # Fallback SQLite cho kiểm thử cục bộ khi chưa cấu hình DATABASE_URL trong .env
    DATABASE_URL = "sqlite:///./orders_local.db"
    logger.warning(
        "Chưa thiết lập DATABASE_URL trong .env; tạm dùng SQLite cục bộ: %s",
        DATABASE_URL,
    )

engine_kwargs: dict = {}

if DATABASE_URL.startswith("sqlite"):
    engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    # Bật NullPool khi chạy trên Vercel Serverless hoặc qua Supabase Supavisor (cổng 6543)
    if os.getenv("VERCEL") or ":6543" in DATABASE_URL:
        engine_kwargs["poolclass"] = NullPool
        logger.info("Đã kích hoạt NullPool cho kết nối Serverless / Supavisor 6543.")
    else:
        engine_kwargs["pool_pre_ping"] = True

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency cung cấp phiên làm việc CSDL cho mỗi HTTP request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
