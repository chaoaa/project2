"""初始化数据库：创建所有表。

【做什么】
扫描 app/models.py 里所有 ORM 模型，自动 CREATE TABLE IF NOT EXISTS。
对已存在的表不会做任何破坏（不删数据）。

【何时运行】
- 第一次部署
- 加了新表 / 新字段后（注意：仅 CREATE，不会改老表结构；老表加字段需要迁移工具如 Alembic）

【用法】
    cd backend
    python ../scripts/init_db.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# 把 backend 加入 sys.path，让脚本能 import app.*
# Path 操作：
#   __file__ = scripts/init_db.py 的绝对路径
#   .parent.parent = scripts/init_db.py → scripts → 项目根目录
ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
# insert(0, ...) 而不是 append：让 backend 目录优先级最高，避免被同名包覆盖
sys.path.insert(0, str(BACKEND_DIR))


def main() -> int:
    """脚本入口。返回值会被 sys.exit() 用作退出码（0=成功）。"""
    # 注意：这两行 import 必须放在修改 sys.path 之后
    # noqa: WPS433 告诉 lint 这是有意为之的
    from app.config import settings  # noqa: WPS433
    from app.database import init_db  # noqa: WPS433

    print(f"[init_db] 数据库连接：{settings.database_url}")
    init_db()
    print("[init_db] ✅ 所有表创建完毕")
    return 0


# Python 惯用法：仅当文件被直接运行（而非被 import）时才执行 main
# raise SystemExit(...) 等价于 sys.exit(...)，但更"现代"
if __name__ == "__main__":
    raise SystemExit(main())
