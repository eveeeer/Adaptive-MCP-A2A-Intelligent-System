# from tavily import TavilyClient
# # 初始化客户端
# client = TavilyClient(api_key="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")
# response = client.search(
#     query="今日成都天气",
#     max_results=1,
#     # topic="news"
# )
# # print(response)
# first_result = response["results"][0]
# title = first_result.get("content", "")
# url = first_result.get("url", "")
# print("Title:", title)
# print("URL:", url)

from openai import OpenAI

# DeepSeek 配置
client = OpenAI(
    api_key='sk-7b79511172fb41d39e733d29eeffa29e',
    base_url="https://api.deepseek.com")
# 官方格式
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "中国最著名的篮球运动员是谁"},
    ],
    stream=False
)

print(response.choices[0].message.content)