from transformers import AutoTokenizer, AutoModel
import torch
# model_name = "BAAI/bge-base-zh"
# tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="D:/1mair/NLP/AdaptiveAgent/model/bge_cache")
# model = AutoModel.from_pretrained(model_name, cache_dir="D:/1mair/NLP/AdaptiveAgent/model/bge_cache")

model_path = ".\\model\\bge_cache\\models--BAAI--bge-base-zh\\snapshots\\0e5f83d4895db7955e4cb9ed37ab73f7ded339b6"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModel.from_pretrained(model_path)

model.eval()
sentences_1="你好"

def get_embedding(text: str):
    # tokenize
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)

    with torch.no_grad():
        outputs = model(**inputs)
        # 取 CLS 向量
        embedding = outputs.last_hidden_state[:, 0]

    # L2 标准化
    embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
    return embedding
emb = get_embedding("这是一个测试句子")
print(emb.shape)
