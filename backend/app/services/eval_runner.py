"""评测执行器：批量执行评测任务（核心调度器）。

【整体流程】
EvalRun（创建）
   ├→ 加载 dataset 的所有 EvalCase
   ├→ 每条 case：
   │    ├→ TargetSystemClient 调用被测系统 → TargetOutput
   │    ├→ 串行调用各 evaluator → List[EvaluatorResult]
   │    ├→ MetricService 加权求总分
   │    ├→ ErrorAnalyzer 归因
   │    └→ 写入 EvalResult
   └→ 汇总写入 EvalRun + 自动生成 Report

【设计要点】
1. 同步执行（先保证可运行），未来可换 Celery / Dramatiq
2. 异常隔离的两层防御：
   - _safe_eval：单个 evaluator 抛异常不影响其它 evaluator
   - try/except 包住整个 _execute_case：单条 case 失败也写一条失败记录
3. 每条 case 完成立刻 commit，前端可实时查看进度
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.evaluators.agent_evaluator import AgentEvaluator
from app.evaluators.base import EvaluatorResult, TargetOutput
from app.evaluators.citation_evaluator import CitationEvaluator
from app.evaluators.cost_latency_evaluator import CostLatencyEvaluator
from app.evaluators.generation_evaluator import GenerationEvaluator
from app.evaluators.judge_llm import JudgeLLMEvaluator
from app.evaluators.retrieval_evaluator import RetrievalEvaluator
from app.evaluators.rule_evaluator import RuleEvaluator
from app.models import Dataset, EvalCase, EvalResult, EvalRun
from app.services.error_analyzer import classify_error
from app.services.metric_service import compute_overall_score
from app.services.target_client import TargetSystemClient
from app.services.trace_collector import serialize_trace
from app.utils.json_utils import safe_dumps
from app.utils.logger import logger


class EvalRunner:
    """单次评测运行器。

    一个 Runner 实例对应一次 EvalRun，绑定一个 DB session 和一个 TargetClient。
    """

    def __init__(
        self,
        db: Session,
        target_base_url: Optional[str] = None,
        enable_judge: Optional[bool] = None,
    ) -> None:
        self.db = db
        # 一次 run 内复用同一个 client（连接池复用）
        self.target = TargetSystemClient(base_url=target_base_url)

        # 实例化所有 evaluator（无状态，可复用）
        self.rule_eval = RuleEvaluator()
        self.retrieval_eval = RetrievalEvaluator()
        self.generation_eval = GenerationEvaluator()
        self.citation_eval = CitationEvaluator()
        self.agent_eval = AgentEvaluator()
        self.latency_eval = CostLatencyEvaluator()
        # judge 通过 enable_judge 控制开关
        self.judge_eval = JudgeLLMEvaluator(enable=enable_judge)

    # =====================================================================
    # 入口 1：创建 EvalRun（不启动执行）
    # =====================================================================
    def create_run(
        self,
        name: str,
        dataset_id: int,
        target_base_url: str,
        target_version: str = "",
        run_config: Optional[Dict[str, Any]] = None,
    ) -> EvalRun:
        """创建一条 EvalRun 记录，状态 pending。"""
        ds = self.db.get(Dataset, dataset_id)
        if ds is None:
            raise ValueError(f"找不到 dataset_id={dataset_id}")

        run = EvalRun(
            name=name,
            dataset_id=ds.id,
            target_base_url=target_base_url,
            target_version=target_version or "",
            run_config=safe_dumps(run_config or {}, default="{}"),
            status="pending",
            total_cases=ds.case_count,
            completed_cases=0,
        )
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)  # 拿到自增 id
        return run

    # =====================================================================
    # 入口 2：执行 EvalRun（同步阻塞）
    # =====================================================================
    def execute_run(self, run: EvalRun) -> EvalRun:
        """同步执行整个 run。"""
        logger.info(f"[EvalRunner] 开始执行 run_id={run.id} name={run.name}")
        run.status = "running"
        run.started_at = datetime.utcnow()
        self.db.commit()

        # 加载所有 case
        cases = (
            self.db.query(EvalCase)
            .filter(EvalCase.dataset_id == run.dataset_id)
            .order_by(EvalCase.id.asc())
            .all()
        )
        # total_cases 与实际数量同步（万一数据集后来变化）
        run.total_cases = len(cases)
        self.db.commit()

        score_sum = 0.0
        completed = 0

        # ====== 主循环 ======
        for idx, case in enumerate(cases, 1):
            try:
                er = self._execute_case(run, case)
                score_sum += er.overall_score
                completed += 1
                run.completed_cases = completed
                # 每条都 commit，便于前端实时观察进度（但牺牲一些 IO 性能）
                self.db.commit()
                logger.info(
                    f"[EvalRunner] [{idx}/{len(cases)}] case={case.case_id} "
                    f"score={er.overall_score:.2f} error={er.error_type or '-'}"
                )
            except Exception as e:  # noqa: BLE001
                # 防御：单条 case 失败不能让整个 run 崩
                logger.exception(f"[EvalRunner] case 执行异常：{case.case_id}")
                # 写一条失败记录占位，保证 case_id 不丢
                fail = EvalResult(
                    run_id=run.id,
                    case_id=case.case_id,
                    question=case.question,
                    target_answer="",
                    target_citations="[]",
                    target_contexts="[]",
                    success=False,
                    error_message=f"runner_error: {type(e).__name__}: {e}",
                    scores_json="{}",
                    overall_score=0.0,
                    passed=False,
                    error_type="unknown_error",
                    latency_ms=0.0,
                )
                self.db.add(fail)
                completed += 1
                run.completed_cases = completed
                self.db.commit()

        # ====== 收尾 ======
        run.overall_score = round(score_sum / max(1, len(cases)), 4)
        run.status = "finished"
        run.finished_at = datetime.utcnow()
        self.db.commit()

        # 自动生成报告（失败也不影响 run 完成状态）
        try:
            from app.services.report_service import generate_report

            generate_report(self.db, run.id)
        except Exception:  # noqa: BLE001
            logger.exception("[EvalRunner] 报告生成失败，但 run 已完成")

        logger.info(
            f"[EvalRunner] 完成 run_id={run.id} overall_score={run.overall_score:.3f}"
        )
        return run

    # =====================================================================
    # 单条 case 执行（核心逻辑）
    # =====================================================================
    def _execute_case(self, run: EvalRun, case: EvalCase) -> EvalResult:
        """执行一个 case 的完整评测流程。"""
        # ----- 步骤 1：调用被测系统 -----
        target_out = self.target.call_by_mode(case.mode, case.question)

        # ----- 步骤 2：按 mode 选择 evaluator 并调用 -----
        evaluator_results: List[EvaluatorResult] = []

        # rule 总是评（规则评分最便宜也最稳定）
        evaluator_results.append(self._safe_eval(self.rule_eval, case, target_out))

        # retrieval 总是评（rag/agent/retrieve 都需要检索）
        evaluator_results.append(self._safe_eval(self.retrieval_eval, case, target_out))

        # rag/agent 模式才评 generation 和 citation
        if case.mode in ("rag", "agent"):
            evaluator_results.append(self._safe_eval(self.generation_eval, case, target_out))
            evaluator_results.append(self._safe_eval(self.citation_eval, case, target_out))

        # 仅 agent 模式才评 agent（其它模式给中性分跳过）
        if case.mode == "agent":
            evaluator_results.append(self._safe_eval(self.agent_eval, case, target_out))

        # latency 总是评
        evaluator_results.append(self._safe_eval(self.latency_eval, case, target_out))

        # judge：可选；非 retrieve 模式才有意义（retrieve 没答案可评）
        judge_result: Optional[EvaluatorResult] = None
        if self.judge_eval.enabled and case.mode != "retrieve":
            judge_result = self._safe_eval(self.judge_eval, case, target_out)
            evaluator_results.append(judge_result)

        # ----- 步骤 3：综合分计算 -----
        overall = compute_overall_score(case, evaluator_results)
        scores_dict = {er.name: float(er.score) for er in evaluator_results}

        # ----- 步骤 4：错误归因 -----
        # 把总分也塞进 scores 字典，让 classifier 知道是否通过
        scores_with_overall = dict(scores_dict)
        scores_with_overall["__overall__"] = overall["overall_score"]

        # 准备 judge 详情（可能为空）
        judge_for_err = {}
        if judge_result is not None:
            judge_for_err = {"sub_scores": (judge_result.details or {}).get("sub_scores", {})}
        # 把 generation 的详情也带上（含 hallucination_risk）
        gen_res = next((er for er in evaluator_results if er.name == "generation"), None)
        if gen_res is not None:
            judge_for_err["generation_details"] = gen_res.details

        # 通过的 case 不打 error_type
        if overall["passed"]:
            error_type = ""
        else:
            error_type = classify_error(case, target_out, scores_with_overall, judge_for_err)

        # ----- 步骤 5：持久化 EvalResult -----
        # serialize_trace 把 list/dict 转 JSON 字符串
        trace_fields = serialize_trace(target_out)
        result = EvalResult(
            run_id=run.id,
            case_id=case.case_id,
            question=case.question,
            target_answer=trace_fields["target_answer"],
            target_citations=trace_fields["target_citations"],
            target_contexts=trace_fields["target_contexts"],
            target_intent=trace_fields["target_intent"],
            target_tool_name=trace_fields["target_tool_name"],
            target_tool_args=trace_fields["target_tool_args"],
            target_tool_result=trace_fields["target_tool_result"],
            target_confidence=trace_fields["target_confidence"],
            refused=bool(target_out.refused),
            latency_ms=target_out.latency_ms,
            success=bool(target_out.success),
            error_message=target_out.error_message or "",
            # scores_json 包含完整评分细节（前端可展开看）
            scores_json=safe_dumps(
                {
                    "overall_score": overall["overall_score"],
                    "weights": overall["weights"],
                    "scores": overall["scores"],
                    "evaluators": overall["evaluator_results"],
                },
                default="{}",
            ),
            overall_score=overall["overall_score"],
            passed=bool(overall["passed"]),
            error_type=error_type,
        )
        self.db.add(result)
        self.db.flush()
        return result

    @staticmethod
    def _safe_eval(evaluator, case, target):
        """单个 evaluator 的异常隔离封装。

        某个 evaluator 抛异常时返回 0 分结果，不影响其它评分。
        """
        try:
            return evaluator.evaluate(case, target)
        except Exception as e:  # noqa: BLE001
            logger.exception(f"[EvalRunner] evaluator={evaluator.name} 执行失败")
            return EvaluatorResult(
                name=evaluator.name,
                score=0.0,
                passed=False,
                reason=f"evaluator 异常：{type(e).__name__}: {e}",
                details={"exception": True},
            )
