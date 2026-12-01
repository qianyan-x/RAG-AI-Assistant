import config
from openai import OpenAI


class DeepSeekClient:
    def __init__(self,api_key):
        self.client = OpenAI(api_key=api_key, base_url = config.DEEPSEEK_BASE_URL)
        self.history = []
    def generate_answer(self,query,context):
        prompt = f"""
           你是一个专业的学术助手。请严格根据下面提供的【参考资料】，回答用户的【问题】。
           如果参考资料中没有相关信息，请直接回答“根据提供的资料无法回答”。

           【参考资料】：
           {context}

           【问题】：
           {query}
           """
        messages_payload = [{"role":"system","content":"你是一个严谨的科研助手"}]
        messages_payload.extend(self.history)
        messages_payload.append({"role":"assistant","content":prompt})

        try:
            response = self.client.chat.completions.create(
                model = "deepseek-chat",
                messages = messages_payload,
                temperature = 0.3
            )
            answer = response.choices[0].message.content
            # 新增：把这一轮的问答存入客户端自己的记忆里
            self.history.append({"role": "user", "content": query})
            self.history.append({"role": "assistant", "content": answer})
            return answer
        except Exception as e:
            st.error(f"调用 API 失败：{e}")

