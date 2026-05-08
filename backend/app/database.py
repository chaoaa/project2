"""SQLAlchemy 数据库连接与会话管理。

【SQLAlchemy 是什么】
Python 最流行的 ORM（对象-关系映射）框架。
- "ORM"：让你用 Python 类的方式操作数据库，不用手写 SQL。
- 例：db.query(Dataset).filter_by(id=1).first()  ←→  SELECT * FROM datasets WHERE id=1 LIMIT 1

【关键概念】
- Engine：底层数据库连接池
- Session：一次"会话"，相当于一个事务（transaction）
- Base：所有 ORM 模型的基类（在 models.py 中继承）
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """SQLAlchemy 2.x 风格的 Declarative Base。

    所有 ORM 模型（Dataset、EvalCase 等）都继承这个类，
    SQLAlchemy 会自动收集它们生成 CREATE TABLE 语句。
    """

    pass


def _build_engine():
    """根据 .env 中的 DATABASE_URL 构造数据库引擎。"""
    url = settings.database_url
    connect_args = {}
    if url.startswith("sqlite"):
        # SQLite 默认禁止跨线程使用同一个连接；
        # FastAPI 多线程场景必须设为 False，否则会报 "Thread X but this Connection was created in thread Y"
        connect_args = {"check_same_thread": False}
    # future=True 启用 SQLAlchemy 2.0 风格 API
    return create_engine(url, connect_args=connect_args, future=True)


# 全局唯一的 Engine（连接池）
engine = _build_engine()

# SessionLocal 是一个"Session 工厂"，调用 SessionLocal() 得到一个新 Session 实例
# - autoflush=False：不自动把内存改动同步到 DB（让我们手动控制）
# - autocommit=False：不自动提交事务（必须显式 commit）
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def init_db() -> None:
    """创建所有表。

    这个函数会扫描 Base.metadata 里所有注册过的模型，
    自动 CREATE TABLE IF NOT EXISTS。已存在的表不会被覆盖。
    """
    # 必须先 import models，让 ORM 类执行注册到 Base.metadata
    # noqa: F401 告诉 lint 这个 import 是有副作用的，不是没用
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Iterator[Session]:
    """FastAPI 依赖注入用的 DB session 生成器。

    用法：
        @router.get("/foo")
        def foo(db: Session = Depends(get_db)):
            ...

    工作原理：
    1. yield 之前的代码：请求开始时执行（创建 Session）
    2. yield db：把 Session 传给路由函数
    3. yield 之后的 finally：请求结束后执行（关闭 Session）
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """同步代码中使用的上下文管理器。

    用法：
        with session_scope() as db:
            db.add(some_obj)
            # 退出 with 块时自动 commit；异常时自动 rollback

    与 get_db() 的区别：
    - get_db 用于 FastAPI 路由（不自动 commit）
    - session_scope 用于脚本 / 后台任务（自动 commit / rollback）
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
