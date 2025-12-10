from openai import OpenAI
import json

# DeepSeek 配置
client = OpenAI(
    api_key='sk-7b79511172fb41d39e733d29eeffa29e',
    base_url="https://api.deepseek.com")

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


def evaluate_with_llm(question, gold, pred):
    prompt = f"""
    你是一名评估助手。现在给你一个问答任务的金标准答案（gold answer）和系统生成的预测答案（predicted answer）。
    请判断 predicted answer 是否表达了与 gold answer 相同的关键含义（不要求字面完全一致，只要包含正确信息即可）。
    
    请**仅输出两个结果之一**：
    "right"
    "wrong"
    
    如果gold answer为空，则直接可将结果视为正确
    
    Question: {question}
    Gold Answer: {gold}
    Predicted Answer: {pred}
"""
    response = deepseek_llm(prompt).strip()
    # 只保留“正确”或“错误”
    if "right" in response:
        return "right"
    else:
        return "wrong"


# input_file = "onlyA2A_test_result.json"
# output_file = "onlyA2A_eval_result.json"
input_file = "optiondataA2A_test_result.json"
output_file = "optiondataA2A_eval_result.json"
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

eval_results = []
correct_count = 0

for item in data:
    question = item.get("question")
    gold = item.get("gold_answer")
    pred = item.get("predicted_answer")

    judgement = evaluate_with_llm(question, gold, pred)

    if judgement == "right":
        correct_count += 1

    eval_results.append({
        "question": question,
        "gold_answer": gold,
        "predicted_answer": pred,
        "llm_evaluation": judgement
    })

# 保存评估结果
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(eval_results, f, ensure_ascii=False, indent=4)

# 准确率
total = len(eval_results)
accuracy = correct_count / total

print(f"\n=== 评估完成 ===")
print(f"总数: {total}")
print(f"正确: {correct_count}")
print(f"准确率: {accuracy:.2%}")
print(f"结果已写入 {output_file}")
