#!/usr/bin/env python3
"""客服知识库 / 工单分流 Agent 系统 — 主入口。

用法:
    python main.py                          # 交互模式
    python main.py --index                  # (首次) 索引知识库
    python main.py --query "如何重置密码"    # 单次查询
"""

import sys
import os
import argparse
import json
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich import box

os.environ.setdefault("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
os.environ.setdefault("OPENAI_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
os.environ.setdefault("LLM_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini"))

from pipeline import CustomerServicePipeline, PipelineResult
from config import LLMConfig

console = Console()

def print_banner():
    console.print(Panel(
        "[bold cyan]客服知识库 / 工单分流 Agent 系统[/bold cyan]\n"
        "[dim]Intent → Retrieval → Diagnosis → Response → Escalation[/dim]",
        border_style="cyan",
    ))

def print_result(result: PipelineResult):
    """格式化输出流水线结果。"""

    # 意图
    intent = result.intent
    intent_color = {"angry": "red", "negative": "yellow", "neutral": "white", "positive": "green"}.get(
        intent.get("sentiment", "neutral"), "white"
    )
    console.print(Panel(
        f"[bold]意图: {intent.get('intent', 'N/A')}[/bold]  |  "
        f"紧急度: {intent.get('urgency', 'N/A')}/5  |  "
        f"情绪: [{intent_color}]{intent.get('sentiment', 'N/A')}[/{intent_color}]\n"
        f"可自动解决: {'✓' if intent.get('auto_resolvable') else '✗'}  |  "
        f"置信度: {intent.get('confidence', 0):.1%}\n"
        f"摘要: {intent.get('summary', '')}",
        title="🔍 Step 1: 意图识别",
        border_style="blue",
    ))

    # 检索
    retrieval = result.retrieval
    if retrieval:
        match_info = f"匹配 {len(retrieval.get('results', []))} 条结果"
        if retrieval.get("best_match"):
            best = retrieval["best_match"]
            source_tag = "FAQ" if best["source"] == "faq" else "工单"
            match_info += f" | 最佳匹配: [{source_tag}] 相关度 {best['score']:.1%}"
        console.print(Panel(match_info, title="📚 Step 2: 知识库检索", border_style="green"))

    # 诊断
    diagnosis = result.diagnosis
    if diagnosis:
        diag_text = f"诊断: {diagnosis.get('diagnosis', '')}\n"
        diag_text += f"信息充足: {'✓' if diagnosis.get('confident_enough') else '✗'}  |  置信度: {diagnosis.get('diagnosis_confidence', 0):.1%}\n"
        missing = diagnosis.get("missing_key_info", [])
        if missing:
            diag_text += f"缺失信息: {', '.join(missing)}\n"
        fuq = diagnosis.get("follow_up_questions", [])
        if fuq:
            diag_text += "\n[bold yellow]追问:[/bold yellow]\n"
            for i, q in enumerate(fuq, 1):
                opts = f" [{', '.join(q.get('options', []))}]" if q.get("options") else ""
                diag_text += f"  {i}. {q['question']}{opts}\n"
                diag_text += f"     [dim]理由: {q.get('reason', '')}[/dim]\n"
        console.print(Panel(diag_text.strip(), title="🩺 Step 3: 诊断分析", border_style="yellow"))

    # 回复
    response = result.response
    if response and response.get("reply"):
        console.print(Panel(
            Markdown(response["reply"]),
            title="💬 Step 4: 生成的回复",
            border_style="bright_green",
        ))

    # 升级
    escalation = result.escalation
    if escalation:
        esc_color = "red" if escalation.get("should_escalate") else "green"
        esc_text = f"是否升级: {'是 ⚠' if escalation.get('should_escalate') else '否'}\n"
        esc_text += f"级别: {escalation.get('escalation_level', 'N/A')}  |  优先级: {escalation.get('priority', 'N/A')}\n"
        esc_text += f"建议团队: {escalation.get('suggested_team', 'N/A')}  |  SLA: {escalation.get('sla_minutes', 'N/A')}分钟\n"
        if escalation.get("human_summary"):
            esc_text += f"\n[dim]人工坐席摘要:[/dim]\n{escalation['human_summary'][:500]}"
        console.print(Panel(esc_text, title="🚨 Step 5: 升级判断", border_style=esc_color))

    # 路由决策
    route_color = {"auto_reply": "green", "follow_up": "yellow", "escalate": "red"}
    console.print(Panel(
        f"[bold {route_color.get(result.route, 'white')}]路由决策: {result.route}[/bold {route_color.get(result.route, 'white')}]\n"
        f"{result.summary}",
        border_style=route_color.get(result.route, "white"),
    ))

def interactive_mode(pipeline: CustomerServicePipeline):
    """交互式对话模式。"""
    console.print("[dim]输入 /quit 退出, /reset 重置对话, /json 查看原始 JSON[/dim]\n")
    pipeline.diagnosis_agent.reset()

    while True:
        try:
            user_input = console.input("[bold cyan]你[/bold cyan] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]再见。[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "/q"):
            break
        if user_input.lower() == "/reset":
            pipeline.diagnosis_agent.reset()
            console.print("[dim]对话已重置[/dim]")
            continue
        if user_input.lower() == "/json":
            # 如果上一次有结果，打印 JSON
            continue

        console.print()
        result = pipeline.process(user_input)

        if user_input.lower() == "/json":
            console.print_json(json.dumps(result.__dict__, ensure_ascii=False, default=str))
            continue

        print_result(result)

        # 如果需要追问，等用户回复后继续
        if result.needs_follow_up:
            console.print("\n[bold yellow]请补充上述信息:[/bold yellow]")
            replies = []
            for q in result.follow_up_questions:
                try:
                    reply = console.input(f"  [yellow]{q['question'][:60]}...[/yellow] > ").strip()
                    if reply:
                        replies.append(f"Q: {q['question']} A: {reply}")
                except (EOFError, KeyboardInterrupt):
                    break
            if replies:
                console.print("\n[dim]基于补充信息重新分析...[/dim]\n")
                result2 = pipeline.process_with_follow_up(user_input, replies, result)
                print_result(result2)

        console.print()

def single_query(pipeline: CustomerServicePipeline, query: str):
    """单次查询模式。"""
    result = pipeline.process(query)
    print_result(result)

def main():
    parser = argparse.ArgumentParser(description="客服知识库工单分流系统")
    parser.add_argument("--query", "-q", type=str, help="单次查询")
    parser.add_argument("--index", "-i", action="store_true", help="索引知识库")
    parser.add_argument("--api-key", type=str, help="OpenAI API Key")
    parser.add_argument("--base-url", type=str, help="API Base URL")
    parser.add_argument("--model", type=str, help="LLM Model")
    args = parser.parse_args()

    # 配置
    llm_config = LLMConfig()
    if args.api_key:
        llm_config.api_key = args.api_key
    if args.base_url:
        llm_config.base_url = args.base_url
    if args.model:
        llm_config.model = args.model

    if not llm_config.api_key or llm_config.api_key == "sk-your-api-key":
        console.print("[yellow]⚠ 未设置 API Key，请通过 --api-key 或环境变量 OPENAI_API_KEY 设置[/yellow]")
        console.print("[dim]示例: python main.py --api-key sk-xxx --base-url https://api.deepseek.com/v1 --model deepseek-chat[/dim]")

    print_banner()
    pipeline = CustomerServicePipeline(llm_config=llm_config)

    if args.index:
        console.print("[dim]正在索引知识库...[/dim]")
        stats = pipeline.index_knowledge_base()
        console.print(f"[green]✓ 索引完成: FAQ {stats['faq_count']} 条, 历史工单 {stats['tickets_count']} 条[/green]")

    if args.query:
        single_query(pipeline, args.query)
    elif not args.index:
        # 交互模式前先确保知识库已索引
        try:
            pipeline.index_knowledge_base()
            console.print("[dim]知识库已就绪[/dim]\n")
        except Exception as e:
            console.print(f"[yellow]知识库索引跳过: {e}[/yellow]\n")
        interactive_mode(pipeline)

if __name__ == "__main__":
    main()
