import json

def extract_q(input_file, output_file):
    # 1. 读取源 JSON 文件
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 提取每项的 "q" 字段
    q_list = [item["q"] for item in data if "q" in item]

    # 3. 写入新的 JSON 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(q_list, f, ensure_ascii=False, indent=4)

    print(f"提取完成，共 {len(q_list)} 条数据，已保存到 {output_file}")

# 使用示例
extract_q("D:\\1mair\\NLP\\AdaptiveAgent\\data\\nlpcc-mh.train.json",
          "D:\\1mair\\NLP\\AdaptiveAgent\\data\\output_q.json")
