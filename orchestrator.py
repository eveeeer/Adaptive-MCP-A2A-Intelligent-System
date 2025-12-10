import os
import re
import json
from openai import OpenAI

class OrchestratorAgent:
    """
    用LLM将任务分解成子任务，并分配给Domain Agents。
    """
    def __init__(self, llm_fn, domain_agents):
        self.llm_fn = llm_fn
        self.domain_agents = domain_agents
    # def __init__(self, llm_fn):
    #     self.llm_fn = llm_fn

    def decompose(self, task: str):
        """
        LLM 将自然语言任务分解成 JSON 的子任务列表：
        [
            {"type": "web", "task": "..."},
            {"type": "llm", "task": "..."}
        ]
        """
        prompt = f'''
        ## 背景
        你是一个任务分解助手（Orchestrator Agent）。你的职责是：
        1. 理解用户任务
        2. 将任务拆解为多个可执行的子任务（只有在确实需要时才拆分）
        3. 为每个子任务选择合适的执行类型（仅有两个："web" 或 "llm"）
        4. 最终严格按照要求输出 JSON，不包含任何额外解释        
        你只负责拆解和分配 type，不负责真正解决任务。
        
        ## 子任务拆解规则（非常重要）
        1. **默认优先不拆分**
           - 如果用户任务是一个**单一、可以直接回答的问题**，例如：
             - “中国最著名的篮球运动员的妻子是谁？”
             - “牛顿第一定律是什么？”
             - “1+1 等于几？”
           - 并且可以一次性得到答案，不需要多个工具/步骤配合，
           - 则**不要拆解为多个子任务**，只创建一个子任务即可。
        
        2. **只有在确实需要多步推理/多工具时才拆分**
           - 例如任务本身包含多个目标、多个输出，或需要“先 A 再 B”，才拆成多个子任务。
           - 例如：
             - “先帮我列出近几年诺贝尔物理学奖得主，再分别概括他们的主要贡献。”
             - 这种可以拆成：
               - 子任务1：获取近几年诺贝尔物理学奖得主名单
               - 子任务2：根据名单，概括每位得主的主要贡献
        
        3. **保持原问题的问法，不要模糊化**
           - 如果用户问的是：
             - “谁……？”、“叫什么名字？” → 子任务中也必须问“谁/叫什么名字”
             - “是什么？” → 子任务中也必须是“……是什么”
             - “哪一年 / 多少岁 / 多大 / 多长时间？” → 子任务中也要保留具体问法
        
        ## type 选择规则（"web" vs "llm"）
        **总原则：默认优先使用 "llm"，只有明确需要外部实时/最新信息时才使用 "web"。**
        1. 当子任务满足以下条件时，type 必须为 `"llm"`：
           - 可以仅依靠语言模型已有知识、高中及以下常识、公开常识、百科级事实来回答；
           - 不需要精确到“今天/本周/今年”的最新变化；
           - 不涉及实时数据、动态价格、当天天气、最新新闻等。
           - 典型例子：
             - 历史人物、名人的基本信息
             - 科学定律、数学公式、基础概念解释
             - 写作、改写、总结、翻译、代码生成等
        
        2. 当子任务满足以下任一条件时，type 必须为 `"web"`：
           - 需要**最新/实时信息**，例如：
             - 今日/本周/今年的天气、汇率、股价、新闻、赛事结果、政策变更等；
             - “今天”、“现在”、“最近”、“今年”、“本周”、“最新消息”、“最新价格”等。
           - 用户 **明确要求** 使用网络或外部资料：
             - “帮我上网查一下……”
             - “从网上搜集最近的报道……”
           - 任务本身需要从外部文档/网页中检索具体内容。
           - 示例：
             - “今天成都天气如何？”
             - “最近一周关于特斯拉的新闻有哪些？”
             - “帮我查一下今年诺贝尔物理学奖得主是谁，并说明获奖理由。”
        
        3. **不要为“确认模型答案”而机械使用 web**
           - 如果问题显然是常识级别，直接用 `"llm"` 即可，不要为了所谓“查证”而拆出 `"web"` 子任务。
        
        ## 当前任务
        "{task}"
        
        ## 输出格式（必须严格遵循）        
        只输出一个 JSON 对象，结构如下（注意这只是格式示例，实际内容要根据任务生成）：        
        {{
          "decomposition": ["子任务1的文本内容", "子任务2的文本内容", ...],
          "子任务1": {{
            "task": "拆解后的子任务内容（必须是可独立执行的自然语言指令）",
            "type": "web" 或 "llm"
          }},
          "子任务2": {{
            "task": "拆解后的子任务内容",
            "type": "web" 或 "llm"
          }}
        }}

        ## 重点注意        
        1. 输出内容必须是**严格的 JSON**，不能包含任何注释或多余文本。
        2. `type` 只能为 `"web"` 或 `"llm"`。
        3. 严格按照上述结构输出，不允许加入任何额外解释、自然语言说明。
        4. `"decomposition"` 数组中的元素必须是**具体的子任务文本**，而不是 `"子任务1"` 这类键名。
        5. 拆解任务时：
           - 若一个子任务即可完成用户需求，就只生成一个子任务。
           - 每个子任务必须语义清晰、可独立执行。
        #    输出内容必须是**严格的 JSON**，不能包含任何注释或多余文本。
        输出内容必须是**严格的 JSON**，不能包含任何注释或多余文本。
        '''

        result = self.llm_fn(prompt)
        # 保险解析
        try:
            subtasks = json.loads(result)
        except:
            raise ValueError("LLM任务分解失败，返回内容无法解析为JSON")

        return subtasks

    # 通用上下文构建
    def build_context(self, total_task, decomposition, current_task, history):
        plan_text = "\n".join([f"- {t}" for t in decomposition])

        if history:
            history_text = "\n".join([f"- {k}: {v}" for k, v in history.items()])
        else:
            history_text = "（无已完成的子任务）"

        return {
            "total_task": total_task,
            "plan_text": plan_text,
            "current_task": current_task,
            "history_text": history_text
        }

    def run(self, task: str):
        subtasks = self.decompose(task)
        results = []
        print(f"当前子任务解析：{subtasks}")
        history = {}  # 用于存储前置任务执行结果
        results = []

        decompose_list = []
        for key in subtasks["decomposition"]:
            # 这里 key 是子任务文本，而非 "子任务1"
            # 所以需要从 subtasks 中找到匹配的 task
            for k, v in subtasks.items():
                if isinstance(v, dict) and v.get("task") == key:
                    decompose_list.append(v)

        print(decompose_list)

        # 执行子任务
        index=0
        for st in decompose_list:
            index+=1
            agent_type = st["type"]
            subtask = st["task"]

            agent = self.domain_agents.get(agent_type)
            if agent is None:
                raise ValueError(f"未知子任务类型: {agent_type}")

            # 存储 {子任务文本: 子任务答案},解决任务之间的依赖问题
            context = self.build_context(
                total_task=task,
                decomposition=subtasks["decomposition"],
                current_task=subtask,
                history=history
            )
            print(f"cur_task:task_{index}--当前强化query补充内容：{context}")

            result_obj = agent.run(subtask, context=context)

            results.append({
                "web_search_content": result_obj["web_content"],
                "result": result_obj["answer"],
            })
            # 更新前置依赖项的内容
            history[subtask] = result_obj["answer"]
            print(f"historyInfomation：{history}")

        return decompose_list, results
