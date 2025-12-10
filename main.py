from agents import LLMAgent, WebSearchAgent
from orchestrator import OrchestratorAgent
import os,json
from openai import OpenAI
from mcp_db import MCPDB
# DeepSeek 配置
client = OpenAI(
    api_key='yourAPIKey',
    base_url="https://api.deepseek.com")
# 官方格式
# response = client.chat.completions.create(
#     model="deepseek-chat",
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant"},
#         {"role": "user", "content": "Hello"},
#     ],
#     stream=False
# )
#
# print(response.choices[0].message.content)

def deepseek_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt},
        ],
        stream=False
    )
    return response.choices[0].message.content

# 初始化mcp_db RAG
mcp_db_ = MCPDB(llm_fn=deepseek_llm)

# 初始化 Domain_Agents
llm_agent = LLMAgent(llm_fn=deepseek_llm)
web_agent = WebSearchAgent(llm_fn=deepseek_llm)
domain_agents = {
    "llm": llm_agent,
    "web": web_agent
}

orchestrator = OrchestratorAgent(
    llm_fn=deepseek_llm,
    domain_agents=domain_agents
)


if __name__ == "__main__":

    # =========mcp RAG===========
#     task_mcp='''
#     27. 根据国家药品监督管理局，公安部，国家卫⽣健康委员会的有关规定，⼜服固体制剂每剂量单位含羟考酮碱不超过5毫克，且不含其他⿇醉药品，精神药品或者药品类易制毒化学品的复⽅制剂列⼊（）。
#
#         选项：
#         A: 含⿇醉药品复⽅制剂的管理
#         B: 第⼆类精神药品管理
#         C: 第⼀类精神药品管理
#         D: 医疗⽤毒性药品管理
# '''
#     task_mcp='''
#     明天成都天气
#     '''


    # # 读取 test_data.json
    # with open("./test_data.json", "r", encoding="utf-8") as f:
    #     test_data = json.load(f)
    # # 存测试结果，之后由llm进行评估是否正确
    # results = []
    #
    # for item in test_data:
    #     question = item.get("question", "")
    #     # 同时储存每个query的正确答案用于测评
    #     gold_answer = item.get("answer", "")
    #
    #     print(f"\n=== Running question: {question} ===")
    #
    #     # 调用系统，相似度>=0.8走mcp链路
    #     result_mcp = mcp_db_.answer_with_rag(question, threshold=1.0)
    #
    #     if result_mcp:
    #         # ========= MCP RAG 分支 =========
    #         route = "MCP"
    #         final_answer = result_mcp.get("final_answer", "")
    #         final_answer = final_answer.split("+", 1)[1] if "+" in final_answer else final_answer
    #
    #         predicted_answer = final_answer
    #         similarity = result_mcp.get("similarity", None)
    #         retrieved = result_mcp.get("retrieved", None)
    #
    #         print(f"Route: MCP   |   Answer: {predicted_answer}")
    #
    #     else:
    #         # ========= A2A 分支 =========
    #         route = "A2A"
    #         decompose_res, output = orchestrator.run(question)
    #         predicted_answer = output
    #         similarity = None
    #         retrieved = None
    #
    #         print(f"Route: A2A   |   Answer: {predicted_answer}")
    #
    #     results.append({
    #         "question": question,
    #         "gold_answer": gold_answer,
    #         "predicted_answer": predicted_answer,
    #         "route": route,
    #     })
    #
    # # 写入 result.json
    # with open("optiondataA2A_test_result.json", "w", encoding="utf-8") as f:
    #     json.dump(results, f, ensure_ascii=False, indent=4)
    #
    # print("\n\n=== All Done! Results saved to result.json ===")

    query='''
请说出微分方程的发明人的研究领域是什么？
    '''
    threathold=0.80
    result_mcp = mcp_db_.answer_with_rag(query,threathold)
    if result_mcp:
        print("====mcp====")
        res = result_mcp["final_answer"]
        res = res.split("+", 1)[1] if "+" in res else res
        print(f"final_answer:{res}\n")
        print("score:",result_mcp["similarity"])
        print("retrieved_data:",result_mcp["retrieved"])
    else:
        print("====A2A====")
        decompose_res,output = orchestrator.run(query)
        print("\n=== Final Output ===")
        print(f"Plan And Agent Type：{decompose_res}")
        print(output)

