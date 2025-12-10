import os, json, faiss
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch

# ======== 加载本地 BGE 模型 ========
model_path = "./model/bge_cache/models--BAAI--bge-base-zh/snapshots/0e5f83d4895db7955e4cb9ed37ab73f7ded339b6"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path)
model.eval()

print("BGE 模型加载完成！")

# ======== 定义 embedding 函数 ========
def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0]  # CLS 向量
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)  # L2 归一化
    return emb[0].cpu().numpy().astype("float32")

# ======== 读取 JSON ========
'''
    读取医学数据，用于构建mcp下的本地知识库，用于稠密向量检索
    知识库前置资料：{
      "question": "...",
      "option": {...},
      "analysis": "...",
      "answer": "B",
      "question_type": "...",
      "source": "..."
    }
'''
data = []
questions = []
with open("./InfoData.json", "r", encoding="utf-8") as f:
    data = json.load(f)

questions = [item["question"] for item in data]
print(f"加载 question 数量: {len(questions)}")
print(f"e.g.,{questions[0]}")

# ========== 对questions进行embedding ==========
vectors = np.vstack([get_embedding(q) for q in questions]).astype("float32")
dimension = vectors.shape[1]
print("Embedding 生成完毕，shape =", vectors.shape)

index = faiss.IndexFlatIP(dimension)
index.add(vectors)
print("FAISS 索引构建完成，共向量数:", index.ntotal)
# 保存索引
faiss.write_index(index, "flat_knowledge.index")
# 保存 meta 信息（存所有字段）
with open("./flat_meta.jsonl", "w", encoding="utf-8") as f:
    for item in data:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("知识库构建完毕！")

