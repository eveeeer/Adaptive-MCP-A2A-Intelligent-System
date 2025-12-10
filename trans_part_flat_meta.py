import json

input_file = "InfoData.json"
output_file = "trans_flat_meta.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

new_data = []

for item in data:
    question = item.get("question", "")
    options = item.get("option", {})
    answer = item.get("answer", "")

    # 将选项拼接成如下格式：
    # A. xxx
    # B. xxx
    # ...
    option_text = "\n".join([f"{k}. {v}" for k, v in options.items()])

    # 合并 question + option
    merged_question = f"{question}\n{option_text}"

    new_data.append({
        "question": merged_question,
        "answer": answer
    })

# 写入新 JSON
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(new_data, f, ensure_ascii=False, indent=4)

print("转换完成，已保存为 new_data.json")
