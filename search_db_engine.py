import json
import faiss
import torch
from transformers import AutoTokenizer, AutoModel

# ========== 加载模型 ==========
model_path = "./model/bge_cache/models--BAAI--bge-base-zh/snapshots/0e5f83d4895db7955e4cb9ed37ab73f7ded339b6"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path)
model.eval()


# ========== embedding 函数 ==========
def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state[:, 0]
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb[0].cpu().numpy().astype("float32")


# ========== 加载 FAISS 和 meta ==========
index = faiss.read_index("./flat_knowledge.index")

meta = []
with open("./flat_meta.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        meta.append(json.loads(line.strip()))


# ========== 查询 Top1 ==========
def search_top1(query):
    q_emb = get_embedding(query).reshape(1, -1)
    scores, idx = index.search(q_emb, 1)

    score = float(scores[0][0])
    i = int(idx[0][0])
    item = meta[i]

    return {
        "similarity": score,
        "matched_question": item["question"],
        "option": item.get("option", {}),
        "analysis": item.get("analysis", ""),
        "answer": item.get("answer", ""),
        "source": item.get("source", "")
    }


# # ========== 测试 ==========
# if __name__ == "__main__":
#     q = "身上瘙痒"
#     result = search_top1(q)
#     print(json.dumps(result, indent=2, ensure_ascii=False))
