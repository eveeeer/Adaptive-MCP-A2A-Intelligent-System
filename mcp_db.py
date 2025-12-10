# mcp_db.py
import json
from search_db_engine import search_top1

def format_options(option_dict):
    """
    将 options 格式化为 A: xxx\nB: xxx\nC: xxx…
    """
    formatted = []
    for key, value in option_dict.items():
        if value.strip():
            formatted.append(f"{key}: {value}")
    return "\n".join(formatted)


def rebuild_prompt(question,search_result):
    matched_question = search_result["matched_question"]
    options = format_options(search_result["option"])
    similarity_score=search_result["similarity"]
    context = f"原题：{matched_question}\n原题选项:{options}\n解析：{search_result['analysis']}\n答案：{search_result['answer']}"
    # print(f"------------ADD:{context}")
    # 构造 prompt
    # 任务目标：根据检索出的文档仔细思考并回答给出的问题，请直接正确答案选项，不要输出其他内容。
    # rag_prompt = f"""
    # 任务目标：
    # 根据检索出的文档仔细思考并回答给出的问题。
    #
    # 作答规则（请严格遵守）：
    #
    # 1. 判断题目类型：
    #    - **若当前用户问题本身包含选项（如出现A/B/C/D等明确选项），视为选择题。**
    #    - **若当前用户问题没有出现选项，且未要求“选择正确答案”，视为问答题。**
    #
    # 2. **选择题**作答要求：
    #    - 只输出正确答案的选项字母（如：A 或 C 或 ABC）。
    #    - 不要输出任何解释、推理过程或附加内容。
    #
    # 3. **问答题**作答要求：
    #    - 根据检索内容给出准确、清晰的文字回答。
    #    - 不要输出选项字母作为答案。
    #
    # 4. 其他规则：
    #    - 若检索内容未包含确切答案，可基于类比推理作答，但仍需遵循题目类型的输出规则。
    #
    # **当前问题**
    # {question}
    #
    # 检索到的相关信息：
    # {context}
    #
    # 举例：
    # 当前问题：能够抑制尿酸⽣成的抗痛风药物是什么（当前提问问题没有给出选项信息，即为**问答题**，因此需回答简要准确的文字，**而非字母选项**）
    # 检索到的相关信息：92. 抑制尿酸⽣成的抗痛风药物是（）。', 'option': {{'A': '双氯芬酸', 'B': '秋⽔仙碱', 'C': '苯溴马隆', 'D': '双醋瑞因', 'E': '⾮布司他'}}, 'analysis': '', 'answer': 'E', 'source': '2021年执业药师职业资格考试《药学专业知识（⼆）》'
    # 回答：问答题+⾮布司他
    #
    # 请输出题目类型+最终答案：
    # - 若为选择题，输出选择题+选项字母；
    # - 若为问答题，输出问答题+文字答案；
    # 不要加入多余内容。
    # """
    rag_prompt=f"""
任务目标：
根据检索出的文档仔细思考并回答给出的问题。

作答规则（请严格遵守）：

一、题型判断（核心规则）
仅根据 **当前用户问题本身的内容** 判断题型：
1. 当且仅当当前用户问题中出现明确列出的选项（如 “A.” “B.” “C.” ），或出现“请选择”“选择正确答案”等字样时，才视为 **选择题**。
2. 若当前用户问题中 **没有出现任何选项**，也没有要求“选择”，则无论检索内容是否为选择题来源，一律视为 **问答题**。

# 特别强调：
- 检索到的原题若为选择题，但当前用户问题未给出选项，不得判为选择题。
- “出现括号（ ）”不算选择题标志，不能作为判断依据。

二、选择题作答要求：
- 只输出正确答案选项字母（如：A 或 C 或 ABC）。
- 不要输出解释、推理或任何多余内容。

三、问答题作答要求：
- 根据检索内容输出准确、清晰的文字答案。
- 不能输出字母选项，必须输出文字。

四、推理规则：
- 若检索内容包含答案，直接基于检索信息回答。
- 若检索内容没有明确答案，可进行类比推理，但仍须遵守题型输出规则。

当前问题：
{question}

检索到的相关信息：
{context}

示例（请严格学习这一模式）：
当前问题：能够抑制尿酸生成的抗痛风药物是什么？
（当前问题未给出选项 → 判定为问答题）

检索内容：原题为选择题，答案为 E（非布司他）

正确输出：问答题+非布司他

请输出题目类型+最终答案：
- 若为选择题，输出：选择题+选项字母
- 若为问答题，输出：问答题+文字答案
不要加入多余内容。
"""
    return rag_prompt,similarity_score

class MCPDB:
    """负责 RAG 检索 + Prompt 构建 + LLM 调用"""
    def __init__(self, llm_fn):
        self.llm_fn = llm_fn

    def rag(self, question: str):
        """执行 RAG 检索并生成 prompt"""
        print("正在检索知识库获取相关信息……\n")
        result = search_top1(question)
        prompt ,similarity_score = rebuild_prompt(question, result)
        return prompt, result,similarity_score

    def answer_with_rag(self, question: str,threshold):
        """执行完整 RAG → LLM 推理流程"""
        prompt, retrieved,similarity_score = self.rag(question)
        print(f"similarity_score：{similarity_score}")
        if similarity_score > threshold:
            answer = self.llm_fn(prompt)

            return {
                "final_answer": answer,
                "rag_prompt": prompt,
                "retrieved": retrieved,
                "similarity": similarity_score
            }
        else:
            #开启A2A链路
            return False
