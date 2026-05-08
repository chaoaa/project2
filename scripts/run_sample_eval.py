"""命令行端到端评测：导入示例数据集 → 创建评测任务 → 同步执行 → 打印报告路径。

【为什么有这个脚本】
1. 验证整个评测链路是否打通（联调用）
2. CI/CD 中"提交 prompt 改动后自动跑一遍"
3. 不依赖 Streamlit / uvicorn，便于自动化

【与通过 API 调用的区别】
- 这里是同步执行（等所有 case 跑完才返回）
- 通过 API（POST /api/eval-runs）是异步执行（先返回 run_id，后台执行）

【用法】
    cd backend
    python ../scripts/run_sample_eval.py --target http://localhost:8000
    python ../scripts/run_sample_eval.py --judge          # 启用 Judge LLM
    python ../scripts/run_sample_eval.py --dataset 自定义路径.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 把 backend 加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))


def main() -> int:
    # ---- 命令行参数解析 ----
    # argparse：Python 标准库，自动生成 --help 帮助文本
    parser = argparse.ArgumentParser(description="导入示例数据集并执行评测")
    parser.add_argument(
        "--target",
        default=None,
        help="被测系统 base_url（默认读取 .env 中的 DEFAULT_TARGET_BASE_URL）",
    )
    parser.add_argument(
        "--judge",
        action="store_true",  # 该 flag 不需要值，出现即 True
        help="启用 LLM-as-a-Judge（需配置 JUDGE_LLM_API_KEY）",
    )
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "examples" / "sample_eval_dataset.csv"),
        help="评测数据集文件路径",
    )
    parser.add_argument(
        "--name",
        default=f"sample_eval_{int(time.time())}",
        help="评测任务名称",
    )
    args = parser.parse_args()

    # ---- 业务模块导入（必须在 sys.path 修改之后）----
    from app.config import settings  # noqa: WPS433
    from app.database import SessionLocal, init_db  # noqa: WPS433
    from app.services.dataset_service import import_dataset_from_file  # noqa: WPS433
    from app.services.eval_runner import EvalRunner  # noqa: WPS433
    from app.services.report_service import get_latest_report  # noqa: WPS433

    # 第一次跑时建表（已存在不会出错）
    init_db()
    db = SessionLocal()

    try:
        # ===== 步骤 1：导入数据集 =====
        ds_file = Path(args.dataset)
        if not ds_file.exists():
            print(f"❌ 数据集文件不存在：{ds_file}")
            return 1

        # 用时间戳作为名称后缀，避免重名（dataset 表 name 是 unique）
        ds_name = f"sample_{int(time.time())}"
        print(f"[1/3] 导入数据集 {ds_file} → name={ds_name}")
        ds = import_dataset_from_file(
            db=db,
            name=ds_name,
            description="脚本自动导入的示例数据集",
            file_path=ds_file,
        )
        print(f"      ✅ dataset_id={ds.id}, case_count={ds.case_count}")

        # ===== 步骤 2：创建评测任务 =====
        target_base_url = (args.target or settings.default_target_base_url).rstrip("/")
        print(f"[2/3] 创建评测任务 target={target_base_url} judge={args.judge}")
        runner = EvalRunner(db=db, target_base_url=target_base_url, enable_judge=args.judge)
        run = runner.create_run(
            name=args.name,
            dataset_id=ds.id,
            target_base_url=target_base_url,
            target_version="cli_sample",
            run_config={"source": "scripts/run_sample_eval.py", "judge": args.judge},
        )
        print(f"      ✅ run_id={run.id}")

        # ===== 步骤 3：同步执行（这是这个脚本与 API 的关键区别）=====
        print(f"[3/3] 执行评测...（同步，可能需要几十秒到几分钟）")
        run = runner.execute_run(run)
        print(f"      ✅ status={run.status}, overall_score={run.overall_score:.3f}")

        # ===== 打印报告路径 =====
        rep = get_latest_report(db, run.id)
        if rep:
            print("\n========================================")
            print(f"📄 JSON 报告：{rep.report_path_json}")
            print(f"📊 Excel 报告：{rep.report_path_excel}")
            print("========================================")
        return 0

    except Exception as e:  # noqa: BLE001
        # 异常详情打印到 stderr，便于 CI 定位
        import traceback

        traceback.print_exc()
        print(f"❌ 执行失败：{type(e).__name__}: {e}")
        return 2

    finally:
        # 无论成功失败都要关闭 DB session（释放资源）
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
