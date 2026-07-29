"""数据库连接管理

SQLite 连接管理，提供线程安全的上下文管理器。
"""
import json
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from .config import settings


def get_db_path() -> str:
    """获取数据库文件路径，自动创建父目录"""
    path = Path(settings.sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


@contextmanager
def get_db():
    """数据库连接上下文管理器（启用 WAL 模式提高并发）"""
    conn = sqlite3.connect(get_db_path(), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def safe_in_query(db, sql_template: str, ids: list[int]) -> sqlite3.Cursor:
    """安全执行 SQL IN 查询

    替代 f"WHERE id IN ({placeholders})" 模式，
    自动生成 ? 占位符并绑定参数，避免 SQL 注入风险。

    用法：
        rows = safe_in_query(db,
            "SELECT * FROM t WHERE id IN ({placeholders})",
            [1, 2, 3]).fetchall()

    参数:
        db: 数据库连接
        sql_template: SQL 模板，含 {placeholders} 占位符
        ids: ID 列表（会自动去重排序）

    返回:
        sqlite3.Cursor
    """
    if not ids:
        return db.execute(sql_template.replace("IN ({placeholders})", "IN (NULL)"))

    # 去重并保持顺序
    unique_ids = list(dict.fromkeys(ids))
    placeholders = ",".join("?" * len(unique_ids))
    sql = sql_template.replace("{placeholders}", placeholders)
    return db.execute(sql, unique_ids)


def init_db():
    """初始化数据库表结构"""
    with get_db() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS parent_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                source_doc TEXT NOT NULL DEFAULT '',
                category TEXT DEFAULT '',
                tags TEXT DEFAULT '',
                metadata TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS child_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                parent_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                seq_order INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (parent_id) REFERENCES parent_chunks(id)
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message_id TEXT NOT NULL,
                feedback TEXT NOT NULL CHECK(feedback IN ('up', 'down')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_child_parent ON child_chunks(parent_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_message ON feedback(message_id);
        """)
