import json
from tavily import TavilyClient

# --------------- Base Agent -----------------

class Agent:
    def __init__(self, name):
        self.name = name

    def run(self, task: str) -> str:
        #子类必须重写该方法
        raise NotImplementedError


# --------------- LLM Agent ------------------

class LLMAgent(Agent):
    """
    直接让LLM回答的Agent，可替换成任意LLM。
    """
    def __init__(self, llm_fn, name="LLM_Agent"):
        super().__init__(name)
        self.llm_fn = llm_fn

    def run(self, task: str, context=None):
        # -------- 生成上下文文本 --------
        if context:
            total_task = context.get("total_task", "")
            plan_text = context.get("plan_text", "")
            history_text = context.get("history_text", "")
            current_task = context.get("current_task", "")

        llm_prompt = f"""
        你是一名任务执行助手，需根据任务上下文为当前子任务提供简洁、清晰的答案。     
        # 当前子任务
        {current_task}
        
        # 总任务
        {total_task}

        # 全部任务计划
        {plan_text}

        # 已完成的子任务及其结果
        {history_text}

        # 回答要求：
        1. 必须直接回答当前子任务，不要复述题面。
        2. 不要输出推理过程，不要使用“根据”、“因此”之类措辞。
        3. 若问题要具体对象（如名字、时间、人物），必须直接给出。
        4. 不要提供任何多余解释，只输出必要答案。

        # 最终回答（只写答案本身）：
        """
        answer=self.llm_fn(llm_prompt)
        return {
            "web_content": "未使用网络搜索",
            "answer": answer,
        }


# --------------- Web Search Agent ------------

class WebSearchAgent(Agent):
    """
    进行网络搜索的Agent，调用 Tavily API
    """
    def __init__(self,llm_fn, name="WebSearch_Agent"):
        super().__init__(name)
        self.llm_fn = llm_fn

    def run(self, query: str, context=None):
        # # 添加前置问题回复
        # if context:
        #     ctx_text = ", ".join([f"{k}:{v}" for k, v in context.items()])
        #     query = f"{query}（相关背景：{ctx_text}）"

        # 为了提高搜索信息质量，需要优化搜索的关键词，下面首先会使用模型进行query改写
        if context:
            total_task = context.get("total_task", "")
            plan_text = context.get("plan_text", "")
            history_text = context.get("history_text", "")
            current_task = context.get("current_task", "")

        rewrite_prompt = f"""
        你是一名专业的搜索查询问题重写助手。请将用户当前的子任务指令与完整上下文结合，生成一个适合搜索引擎的、清晰、完整、不含指代词的查询语句。
        # 总任务
        {total_task}

        # 全部任务计划
        {plan_text}

        # 当前子任务
        {current_task}

        # 已完成任务及答案
        {history_text}

        # 要求：
        1. 必须消除所有指代词（如“他”“她”“它”“该人物”等），改成具体的人名或实体名称。
        2. 生成一个可直接用于搜索引擎的查询问题。
        3. 查询必须具体、明确，禁止含糊表达。
        4. 不能包含任何无关信息或解释，只输出最终查询句，要求包含信息完整且简洁。

        # 请输出最终用于搜索的 Query（只输出一句话）：
        """
        # 生成适合搜索的 query
        rewrite_search_query = self.llm_fn(rewrite_prompt).strip()
        print(f"rewrite query: {rewrite_search_query}")
        # 初始化tavily客户端
        client = TavilyClient(api_key="yours")
        response = client.search(
            # query="今日成都天气",
            query=rewrite_search_query,
            max_results=1,
        )
        output = response["results"][0]
        content = output.get("content", "")
        url = output.get("url", "")
        # print("Content:", content)
        # print("URL:", url)
        WebSearchContent={
            "content": content,
            "url":url
        }
        web_search_prompt=f'''
        你是一名任务执行助手，需根据搜索引擎获得的参考内容为当前问题提供简洁、清晰的答案。     
        # 当前问题
        {rewrite_search_query}

        # 已完成的子任务及其结果
        {content}
        
        # 要求：
        1. 使用搜索参考内容来帮助回答用户问题。
        2. 不要提及“根据搜索结果”“根据参考内容”等字样。
        3. 不要输出 URL。
        4. 若参考内容不足以回答问题，请结合常识补充说明，但保持客观。
        5. 输出一段清晰、直接回答用户的内容，不需要废话，直接回答问题答案。
        '''
        web_search_response=self.llm_fn(web_search_prompt)
        return {
            "web_content": f"网络搜索到相关内容：{content}",
            "answer": web_search_response,
        }