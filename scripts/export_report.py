"""导出指定 run_id 的报告（JSON + Excel）。

【场景】
1. Streamlit / API 上下载报告失败时，用脚本兜底导出
2. 在 CI 中跑完测试后，自动归档报告到指定目录
3. 重新生成报告（数据库结果改动后）

【用法】
    cd backend
    python ../scripts/export_report.py --run-id 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(description="导出指定 run_id 的报告")
    # required=True：必填参数
    parser.add_argument("--run-id", type=int, required=True, help="EvalRun id")
    args = parser.parse_args()

    from app.database import SessionLocal, init_db  # noqa: WPS433
    from app.models import EvalRun  # noqa: WPS433
    from app.services.report_service import generate_report  # noqa: WPS433

    init_db()
    db = SessionLocal()
    try:
        # 先验证 run_id 存在
        run = db.get(EvalRun, args.run_id)
        if run is None:
            print(f"❌ 找不到 run_id={args.run_id}")
            return 1
        print(f"[export] run_id={run.id} name={run.name} status={run.status}")

        # 强制重新生成（覆盖已有报告）
        rep = generate_report(db, run.id)
        print("✅ 报告已生成")
        print(f"   JSON  : {rep.report_path_json}")
        print(f"   Excel : {rep.report_path_excel}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
