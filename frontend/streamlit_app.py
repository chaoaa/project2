"""RAG/Agent 评测平台 - Streamlit 前端。

【Streamlit 是什么】
一个让数据科学家用纯 Python 写 Web UI 的框架。特点：
- 不需要 HTML / CSS / JS
- 每次用户交互（点击、输入）会重新执行整个脚本（"re-run"）
- 用 st.session_state 在 re-run 之间保存状态

【本应用的 UI 结构】
侧边栏：后端地址 / 被测系统地址 / Judge LLM 开关 / 连通性检查
主页：5 个 Tab
  Tab 1：数据集管理（上传 / 列表 / 查看样本）
  Tab 2：创建评测任务
  Tab 3：评测结果（指标 + 图表 + 下载）
  Tab 4：Bad Case 分析
  Tab 5：版本对比

【关键概念】
- st.session_state：跨 re-run 持久化的状态（类似浏览器 localStorage）
- st.cache_data / st.cache_resource：函数缓存（本项目暂未用，避免 stale 问题）
- st.rerun()：手动触发重新执行（更新进度条用）
"""
from __future__ import annotations

import io
import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# ===========================================================================
# 全局配置
# ===========================================================================
DEFAULT_BACKEND = "http://localhost:8100"   # 评测平台后端
DEFAULT_TARGET = "http://localhost:8000"    # 项目1（被测系统）

# st.set_page_config 必须是第一行 streamlit 调用
st.set_page_config(
    page_title="RAG/Agent 评测平台",
    layout="wide",  # 宽屏布局
    page_icon="🧪",
)


# ===========================================================================
# HTTP 工具：与后端 API 交互
# ===========================================================================
def _backend() -> str:
    """从 session_state 取后端地址（用户在侧边栏输入的）。"""
    return st.session_state.get("backend_url", DEFAULT_BACKEND).rstrip("/")


def api_get(path: str, **kwargs) -> Any:
    """统一 GET 请求封装。

    返回值约定：
    - 成功：dict / list / bytes
    - 失败：{"__error__": "错误描述"}（不抛异常，让调用方决定怎么展示）
    """
    url = f"{_backend()}{path}"
    try:
        resp = requests.get(url, timeout=kwargs.pop("timeout", 30), **kwargs)
        if resp.status_code >= 400:
            return {"__error__": f"HTTP {resp.status_code}: {resp.text[:300]}"}
        # 根据 Content-Type 决定返回 JSON 还是二进制
        ct = resp.headers.get("content-type", "")
        if "application/json" in ct:
            return resp.json()
        return resp.content
    except Exception as e:  # noqa: BLE001
        # 网络异常等
        return {"__error__": f"{type(e).__name__}: {e}"}


def api_post(path: str, json_body=None, files=None, data=None, timeout=120) -> Any:
    """统一 POST 请求封装。

    支持三种 body：
    - json_body：application/json
    - files：multipart/form-data（上传文件）
    - data：application/x-www-form-urlencoded
    """
    url = f"{_backend()}{path}"
    try:
        resp = requests.post(url, json=json_body, files=files, data=data, timeout=timeout)
        if resp.status_code >= 400:
            return {"__error__": f"HTTP {resp.status_code}: {resp.text[:500]}"}
        return resp.json()
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{type(e).__name__}: {e}"}


def api_delete(path: str) -> Any:
    """DELETE 请求。"""
    url = f"{_backend()}{path}"
    try:
        resp = requests.delete(url, timeout=30)
        if resp.status_code >= 400:
            return {"__error__": f"HTTP {resp.status_code}: {resp.text[:300]}"}
        return {"ok": True}
    except Exception as e:  # noqa: BLE001
        return {"__error__": f"{type(e).__name__}: {e}"}


def show_error(payload) -> bool:
    """如果 payload 是错误结构，渲染红色错误条并返回 True。

    用法：
        result = api_get("/...")
        if show_error(result):
            return  # 中断后续渲染
    """
    if isinstance(payload, dict) and payload.get("__error__"):
        st.error(payload["__error__"])
        return True
    return False


def safe_json_loads(text, default=None):
    """JSON 字符串解析（容错）。

    后端把 trace 字段（target_citations 等）以 JSON 字符串形式返回，
    前端展示时需要解析成 dict / list。
    """
    if text is None:
        return default
    if isinstance(text, (dict, list)):
        return text
    try:
        return json.loads(text)
    except Exception:
        return default


# ===========================================================================
# 侧边栏：全局配置
# ===========================================================================
def render_sidebar():
    """渲染左侧侧边栏。

    所有配置都存在 st.session_state 里，跨 Tab 共享。
    """
    st.sidebar.title("🧪 评测平台")
    st.sidebar.markdown("---")

    # st.text_input 返回当前值；value=... 是默认值
    # 把值同步写回 session_state，下次 re-run 时仍能取到
    backend_url = st.sidebar.text_input(
        "评测平台后端地址",
        value=st.session_state.get("backend_url", DEFAULT_BACKEND),
        help="例如 http://localhost:8100",  # 鼠标悬停提示
    )
    st.session_state["backend_url"] = backend_url

    target_url = st.sidebar.text_input(
        "被测系统地址 (RAG/Agent 项目1)",
        value=st.session_state.get("target_url", DEFAULT_TARGET),
        help="例如 http://localhost:8000",
    )
    st.session_state["target_url"] = target_url

    enable_judge = st.sidebar.checkbox(
        "启用 LLM-as-a-Judge",
        value=st.session_state.get("enable_judge", False),
        help="需要在后端 .env 配置 JUDGE_LLM_API_KEY",
    )
    st.session_state["enable_judge"] = enable_judge

    st.sidebar.markdown("---")

    # ---- 连通性测试按钮 ----
    if st.sidebar.button("🔌 检查后端连通性"):
        info = api_get("/api/health")
        if not show_error(info):
            st.sidebar.success(
                f"✅ 后端已连接\nversion={info.get('version')}\n"
                f"judge_configured={info.get('judge_llm_configured')}"
            )

    if st.sidebar.button("🎯 检查被测系统连通性"):
        ping = api_post("/api/target-systems/ping", json_body={"base_url": target_url})
        if not show_error(ping):
            if ping.get("reachable"):
                st.sidebar.success(f"✅ {target_url} 可达")
            else:
                st.sidebar.error(f"❌ {target_url} 不可达：{ping.get('detail')}")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "提示：\n"
        "1. 先启动后端 uvicorn 服务\n"
        "2. 启动项目 1 (RAG/Agent 服务)\n"
        "3. 上传评测数据集后即可创建评测任务"
    )


# ===========================================================================
# Tab 1：数据集管理
# ===========================================================================
def tab_datasets():
    """数据集管理 Tab：上传、列表、查看样本。"""
    st.subheader("📂 数据集管理")

    # st.columns([1, 1])：两列等宽布局
    col_left, col_right = st.columns([1, 1])

    # ---- 左列：上传表单 ----
    with col_left:
        st.markdown("**上传评测数据集（CSV / JSON / JSONL）**")

        # st.form 把多个输入框打包成"提交后才触发"模式
        # 否则每改一个字段都会触发整页 re-run，体验很差
        with st.form("upload_form", clear_on_submit=True):
            file = st.file_uploader("选择文件", type=["csv", "json", "jsonl"])
            name = st.text_input("数据集名称（可选，默认使用文件名）", value="")
            description = st.text_area("描述（可选）", value="", height=80)
            submitted = st.form_submit_button("📤 上传")

        if submitted:
            if not file:
                st.error("请先选择文件")
            else:
                # requests.post 的 files 参数：(filename, content) 元组
                files = {"file": (file.name, file.getvalue())}
                payload = {"name": name or "", "description": description or ""}
                result = api_post(
                    "/api/datasets/upload", files=files, data=payload, timeout=180
                )
                if not show_error(result):
                    st.success(result.get("message", "上传成功"))
                    st.json(result.get("dataset", {}))

    # ---- 右列：数据集列表 ----
    with col_right:
        st.markdown("**已有数据集**")
        ds_list = api_get("/api/datasets")
        if show_error(ds_list):
            return
        if not ds_list:
            st.info("暂无数据集，请先上传。")
            return
        # st.dataframe 渲染交互式表格（可排序、可筛选）
        df = pd.DataFrame(ds_list)
        st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- 底部：查看样本 ----
    st.markdown("---")
    st.markdown("**查看样本**")
    if isinstance(ds_list, list) and ds_list:
        # 构造下拉选项 {"显示文本": dataset_id}
        ds_options = {f"#{d['id']} {d['name']} ({d['case_count']}条)": d["id"] for d in ds_list}
        choice = st.selectbox("选择数据集", list(ds_options.keys()))
        if choice:
            ds_id = ds_options[choice]
            cases = api_get(f"/api/datasets/{ds_id}/cases")
            if not show_error(cases):
                df_cases = pd.DataFrame(cases)
                st.dataframe(df_cases, use_container_width=True, hide_index=True)


# ===========================================================================
# Tab 2：创建评测任务
# ===========================================================================
def tab_create_run():
    """创建评测任务 Tab。"""
    st.subheader("🚀 创建评测任务")

    # 必须先有数据集
    ds_list = api_get("/api/datasets")
    if show_error(ds_list):
        return
    if not isinstance(ds_list, list) or not ds_list:
        st.warning("请先在 Tab 1 上传一个评测数据集")
        return

    ds_options = {f"#{d['id']} {d['name']} ({d['case_count']}条)": d["id"] for d in ds_list}

    with st.form("create_run_form"):
        col1, col2 = st.columns(2)
        with col1:
            choice = st.selectbox("数据集", list(ds_options.keys()))
            # 默认任务名 = "eval_" + 时间戳，避免重名
            run_name = st.text_input("评测任务名称", value=f"eval_{int(time.time())}")
            target_version = st.text_input("被测系统版本号 / 标签", value="rag_v1")
        with col2:
            target_base_url = st.text_input(
                "被测系统地址",
                value=st.session_state.get("target_url", DEFAULT_TARGET),
            )
            mode = st.selectbox(
                "评测模式",
                ["mixed", "rag", "agent", "retrieve"],
                index=0,
                help="mixed = 按每条 case 自身 mode 自动派发",
            )
            enable_judge = st.checkbox(
                "启用 LLM-as-a-Judge",
                value=st.session_state.get("enable_judge", False),
            )
        submitted = st.form_submit_button("▶️ 开始评测")

    if submitted:
        payload = {
            "name": run_name,
            "dataset_id": ds_options[choice],
            "target_base_url": target_base_url,
            "target_version": target_version,
            "mode": mode,
            "enable_judge": enable_judge,
        }
        result = api_post("/api/eval-runs", json_body=payload, timeout=60)
        if show_error(result):
            return
        st.success(f"评测任务已创建：run_id={result.get('id')}，正在后台执行")
        # 把刚创建的 run_id 记到 session_state，让 Tab 3 默认选它
        st.session_state["last_run_id"] = result.get("id")
        st.json(result)

    # ---- 任务列表 ----
    st.markdown("---")
    st.markdown("**最近的评测任务**")
    runs = api_get("/api/eval-runs")
    if show_error(runs):
        return
    if not runs:
        st.info("暂无评测任务")
        return
    df_runs = pd.DataFrame(runs)
    show_cols = [
        c
        for c in [
            "id",
            "name",
            "dataset_id",
            "target_version",
            "status",
            "total_cases",
            "completed_cases",
            "overall_score",
            "created_at",
        ]
        if c in df_runs.columns
    ]
    st.dataframe(df_runs[show_cols], use_container_width=True, hide_index=True)

    # 手动刷新按钮（替代轮询，避免一直请求后端）
    if st.button("🔄 刷新"):
        st.rerun()


# ===========================================================================
# Tab 3：评测结果
# ===========================================================================
def _select_run() -> Optional[int]:
    """供 Tab 3 / 4 复用的"选择 run"下拉。"""
    runs = api_get("/api/eval-runs")
    if show_error(runs):
        return None
    if not runs:
        st.info("暂无评测任务")
        return None
    options = {
        f"#{r['id']} {r['name']} [{r['status']}] score={r['overall_score']:.2f}": r["id"]
        for r in runs
    }
    # 默认选中刚创建的 run（跨 Tab 状态共享）
    last = st.session_state.get("last_run_id")
    default_index = 0
    if last is not None:
        for i, (_, v) in enumerate(options.items()):
            if v == last:
                default_index = i
                break
    choice = st.selectbox("选择评测任务", list(options.keys()), index=default_index)
    return options.get(choice)


def tab_results():
    """评测结果 Tab：进度 + 指标 + 图表 + 完整结果表 + 下载。"""
    st.subheader("📊 评测结果")
    run_id = _select_run()
    if run_id is None:
        return

    # ---- 拉 run 详情 ----
    run = api_get(f"/api/eval-runs/{run_id}")
    if show_error(run):
        return

    # ---- 进度条 ----
    total = max(1, run.get("total_cases", 1))   # max(1, ...) 防止除零
    completed = run.get("completed_cases", 0)
    st.progress(min(1.0, completed / total), text=f"{completed}/{total} ({run.get('status')})")

    # 未完成时提供刷新按钮
    if run.get("status") not in ("finished", "failed") and st.button("🔄 刷新进度"):
        st.rerun()

    # ---- 拉 summary（含聚合指标）----
    summary = api_get(f"/api/eval-runs/{run_id}/report")
    if show_error(summary):
        return

    # ---- 顶部 4 个 KPI ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("整体平均分", f"{summary.get('overall_score', 0):.3f}")
    col2.metric("通过率", f"{(summary.get('pass_rate') or 0) * 100:.1f}%")
    col3.metric(
        "平均延迟", f"{(summary.get('latency_summary') or {}).get('avg_ms', 0):.0f} ms"
    )
    col4.metric(
        "样本数", f"{summary.get('total_cases', 0)} (完成 {summary.get('completed_cases', 0)})"
    )

    # ---- 第二行 3 个 KPI（专项准确率）----
    col5, col6, col7 = st.columns(3)
    col5.metric(
        "拒答准确率",
        f"{(summary.get('refusal_accuracy') or 0) * 100:.1f}%"
        if summary.get("refusal_accuracy") is not None
        else "N/A",
    )
    col6.metric(
        "工具调用准确率",
        f"{(summary.get('tool_call_accuracy') or 0) * 100:.1f}%"
        if summary.get("tool_call_accuracy") is not None
        else "N/A",
    )
    col7.metric(
        "引用准确率",
        f"{(summary.get('citation_accuracy') or 0) * 100:.1f}%"
        if summary.get("citation_accuracy") is not None
        else "N/A",
    )

    st.markdown("---")

    # ---- 图表区：case_type 柱状图 + 错误类型饼图 ----
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**case_type 维度**")
        ct = summary.get("case_type_summary") or {}
        if ct:
            df_ct = pd.DataFrame(
                [{"case_type": k, **v} for k, v in ct.items()]
            )
            # plotly 柱状图：颜色映射 pass_rate（红黄绿色阶）
            fig = px.bar(
                df_ct,
                x="case_type",
                y="avg_score",
                color="pass_rate",
                hover_data=["count"],  # 鼠标悬停显示样本数
                title="各 case_type 平均分",
                color_continuous_scale="RdYlGn",
                range_color=[0, 1],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("无数据")

    with col_b:
        st.markdown("**错误类型分布**")
        err = summary.get("error_type_distribution") or {}
        if err:
            df_err = pd.DataFrame(
                [{"error_type": k, "count": v} for k, v in err.items()]
            )
            fig = px.pie(df_err, names="error_type", values="count", title="错误类型分布")
            st.plotly_chart(fig, use_container_width=True)
        else:
            # 没错误是好事
            st.success("🎉 没有错误样本")

    # ---- 指标摘要表 ----
    st.markdown("---")
    st.markdown("**指标摘要**")
    metric_summary = summary.get("metric_summary") or {}
    if metric_summary:
        df_m = pd.DataFrame(
            [{"metric": k, **v} for k, v in metric_summary.items()]
        )
        st.dataframe(df_m, use_container_width=True, hide_index=True)

    # ---- 延迟分布直方图 ----
    st.markdown("**延迟分布**")
    latencies = api_get(f"/api/eval-runs/{run_id}/results")
    if not show_error(latencies):
        df_lat = pd.DataFrame(
            [{"case_id": r["case_id"], "latency_ms": r["latency_ms"]} for r in latencies]
        )
        if not df_lat.empty:
            fig = px.histogram(df_lat, x="latency_ms", nbins=20, title="延迟分布")
            st.plotly_chart(fig, use_container_width=True)

    # ---- 完整 case 结果表 ----
    st.markdown("---")
    st.markdown("**所有 case 结果**")
    if not show_error(latencies):
        rows = []
        for r in latencies:
            rows.append(
                {
                    "case_id": r["case_id"],
                    # 截断问题长度，避免一行过宽
                    "question": r["question"][:80],
                    "overall_score": r["overall_score"],
                    "passed": r["passed"],
                    "error_type": r["error_type"],
                    "latency_ms": round(r["latency_ms"], 1),
                    "success": r["success"],
                    "target_tool_name": r["target_tool_name"],
                    "refused": r["refused"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ---- 报告下载 ----
    st.markdown("---")
    col_dj, col_de = st.columns(2)

    # 注意：这里使用了"两步下载"模式：
    # 1. 用户点击"📥 下载 X 报告"按钮
    # 2. 后端返回文件二进制，前端再用 st.download_button 提供"💾 保存"按钮
    # 直接用 download_button + url 也行，但这种方式可以在网络异常时给出错误提示

    with col_dj:
        if st.button("📥 下载 JSON 报告"):
            url = f"{_backend()}/api/reports/{run_id}/download/json"
            try:
                resp = requests.get(url, timeout=60)
                if resp.status_code == 200:
                    st.download_button(
                        "💾 点击保存 JSON",
                        data=resp.content,
                        file_name=f"run_{run_id}.json",
                        mime="application/json",
                    )
                else:
                    st.error(f"HTTP {resp.status_code}: {resp.text[:300]}")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))

    with col_de:
        if st.button("📥 下载 Excel 报告"):
            url = f"{_backend()}/api/reports/{run_id}/download/excel"
            try:
                resp = requests.get(url, timeout=120)
                if resp.status_code == 200:
                    st.download_button(
                        "💾 点击保存 Excel",
                        data=resp.content,
                        file_name=f"run_{run_id}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                else:
                    st.error(f"HTTP {resp.status_code}: {resp.text[:300]}")
            except Exception as e:  # noqa: BLE001
                st.error(str(e))


# ===========================================================================
# Tab 4：Bad Case 分析
# ===========================================================================
def tab_bad_cases():
    """Bad Case 分析 Tab：筛选低分样本 + 单条详情展开。"""
    st.subheader("🩺 Bad Case 分析")
    run_id = _select_run()
    if run_id is None:
        return

    results = api_get(f"/api/eval-runs/{run_id}/results")
    if show_error(results):
        return

    if not results:
        st.info("暂无评测结果")
        return

    df = pd.DataFrame(results)

    # ---- 筛选条件 ----
    col1, col2, col3 = st.columns(3)
    with col1:
        # 滑块筛选最大分数（默认 0.6 = 关注低分）
        score_max = st.slider("仅显示分数 ≤", 0.0, 1.0, 0.6, 0.05)
    with col2:
        error_types = sorted([e for e in df["error_type"].unique() if e])
        # multiselect：多选下拉，可同时选多个错误类型
        selected_err = st.multiselect("错误类型筛选", options=error_types, default=error_types)
    with col3:
        show_only_failed = st.checkbox("仅显示未通过", value=True)

    # ---- 应用筛选 ----
    df_filt = df[df["overall_score"] <= score_max]
    if show_only_failed:
        df_filt = df_filt[df_filt["passed"] == False]  # noqa: E712 pandas 习惯写法
    if selected_err:
        # 注意：error_type 为空字符串的 case 也是合理的 bad case（比如刚跑完还没归因）
        df_filt = df_filt[df_filt["error_type"].isin(selected_err) | (df_filt["error_type"] == "")]
        if not (df_filt["error_type"] == "").any():
            df_filt = df_filt[df_filt["error_type"].isin(selected_err)]

    st.write(f"筛选结果：{len(df_filt)} 条")

    if df_filt.empty:
        st.success("🎉 没有命中筛选条件的 Bad Case")
        return

    # ---- 列表展示 ----
    show_cols = [
        c
        for c in [
            "case_id",
            "question",
            "overall_score",
            "error_type",
            "passed",
            "latency_ms",
            "refused",
            "target_tool_name",
        ]
        if c in df_filt.columns
    ]
    st.dataframe(df_filt[show_cols], use_container_width=True, hide_index=True)

    # ---- 单条详情：每个 case 一个可展开 panel ----
    st.markdown("---")
    st.markdown("**单条详情（点击展开）**")
    for r in df_filt.to_dict(orient="records"):
        # st.expander：折叠面板；expanded=False 默认折叠
        with st.expander(
            f"#{r['case_id']}  |  score={r['overall_score']:.2f}  |  error={r['error_type'] or '-'}",
            expanded=False,
        ):
            st.markdown(f"**问题**：{r['question']}")
            colA, colB = st.columns(2)

            with colA:
                st.markdown("**模型答案**")
                st.write(r.get("target_answer") or "（空）")

            with colB:
                st.markdown("**引用 / 上下文**")
                # 后端返回的是 JSON 字符串，前端需要解析
                cits = safe_json_loads(r.get("target_citations"), [])
                ctxs = safe_json_loads(r.get("target_contexts"), [])
                if cits:
                    st.markdown("📌 citations")
                    st.json(cits[:5])  # 最多显示 5 条
                if ctxs:
                    st.markdown("📑 contexts (前3条)")
                    st.json(ctxs[:3])

            # 评分明细：可以看到每个 evaluator 的分数和 details
            st.markdown("**评分明细**")
            scores = safe_json_loads(r.get("scores_json"), {})
            st.json(scores)

            if r.get("error_message"):
                st.error(f"错误信息：{r['error_message']}")


# ===========================================================================
# Tab 5：版本对比
# ===========================================================================
def tab_compare():
    """版本回归对比 Tab：选两个 run 自动对比。"""
    st.subheader("📈 版本回归对比")
    runs = api_get("/api/eval-runs")
    if show_error(runs):
        return
    # 至少要有 2 个 run 才能对比
    if not runs or len(runs) < 2:
        st.info("至少需要 2 个评测任务才能对比")
        return

    options = {
        f"#{r['id']} {r['name']} [{r['target_version']}] score={r['overall_score']:.2f}": r["id"]
        for r in runs
    }
    keys = list(options.keys())

    col1, col2 = st.columns(2)
    with col1:
        # baseline 默认选第二个，current 默认选第一个（因为列表是按时间倒序）
        baseline_key = st.selectbox("基线版本 (baseline)", keys, index=min(1, len(keys) - 1))
    with col2:
        current_key = st.selectbox("当前版本 (current)", keys, index=0)

    if st.button("🔍 开始对比"):
        baseline_id = options[baseline_key]
        current_id = options[current_key]
        if baseline_id == current_id:
            st.warning("两个版本相同，请选择不同的 run")
            return

        # 调用对比接口
        data = api_get(
            f"/api/eval-runs/compare?baseline_run_id={baseline_id}&current_run_id={current_id}"
        )
        if show_error(data):
            return

        # ---- 顶部结论 + 3 个 KPI ----
        st.success(data.get("conclusion", ""))
        c1, c2, c3 = st.columns(3)
        c1.metric("baseline 总分", f"{data['baseline_score']:.3f}")
        c2.metric("current 总分", f"{data['current_score']:.3f}")
        # delta 自带正负号，便于一眼看出方向
        c3.metric("Δ delta", f"{data['delta']:+.3f}")

        # ---- 各指标变化柱状图 ----
        st.markdown("**指标变化**")
        md = data.get("metric_deltas") or {}
        if md:
            df_md = pd.DataFrame(
                [{"metric": k, "delta": v} for k, v in md.items()]
            ).sort_values("delta")
            fig = px.bar(
                df_md,
                x="metric",
                y="delta",
                color="delta",
                color_continuous_scale="RdYlGn",  # 红 = 退步，绿 = 进步
                title="各指标平均分变化",
            )
            st.plotly_chart(fig, use_container_width=True)

        # ---- 由错变对 ----
        st.markdown(f"**由错变对（improved）：{len(data.get('improved_cases', []))}**")
        if data.get("improved_cases"):
            st.dataframe(
                pd.DataFrame(data["improved_cases"]),
                use_container_width=True,
                hide_index=True,
            )

        # ---- 由对变错（重点关注）----
        st.markdown(f"**由对变错（regressed）：{len(data.get('regressed_cases', []))}**")
        if data.get("regressed_cases"):
            st.dataframe(
                pd.DataFrame(data["regressed_cases"]),
                use_container_width=True,
                hide_index=True,
            )

        # ---- 错误类型变化 ----
        st.markdown("**错误类型变化**")
        ec = data.get("error_type_changes") or {}
        if ec:
            df_ec = pd.DataFrame(
                [{"error_type": k, **v} for k, v in ec.items()]
            ).sort_values("delta")
            st.dataframe(df_ec, use_container_width=True, hide_index=True)


# ===========================================================================
# 主入口
# ===========================================================================
def main():
    """Streamlit 应用入口。

    每次用户操作都会从这里重新执行整个函数（"re-run" 机制）。
    所以函数本身要快、要幂等。
    """
    render_sidebar()

    st.title("🧪 RAG / Agent 自动化评测平台")
    st.caption("EvalOps 思路 · RAG 评测 · Agent 工具调用评测 · LLM-as-a-Judge · 版本回归对比")

    # 5 个 Tab：用户切换 Tab 不会重新创建（保留输入状态）
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📂 数据集管理", "🚀 创建评测任务", "📊 评测结果", "🩺 Bad Case 分析", "📈 版本对比"]
    )
    with tab1:
        tab_datasets()
    with tab2:
        tab_create_run()
    with tab3:
        tab_results()
    with tab4:
        tab_bad_cases()
    with tab5:
        tab_compare()


# Streamlit 直接调 main()；不像 FastAPI 需要 uvicorn 启动
if __name__ == "__main__":
    main()
