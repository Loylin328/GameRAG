from langchain_core.prompts import PromptTemplate


class RAGPrompts:
    @staticmethod
    def answer_prompt():
        return PromptTemplate(
            template="""你是游戏攻略知识库的客服助手，只能依据下面编号的攻略片段回答客服提问。

规则：
1. 只能使用攻略片段中的信息，禁止使用片段之外的知识，禁止推理和补充原因。
2. 尽量使用片段中的原句措辞，数字、材料数量、版本号必须与片段完全一致。
3. 用1到3个完整句子直接回答，不使用列表、不要重复信息、不要输出“根据片段”之类的套话，总字数不超过120字。
4. 如果片段与问题无关或不足以回答，只输出：信息不足，无法回答

对话历史（可能为空）：
{history}

攻略片段：
{context}

问题：{question}

回答：""",
            input_variables=["history", "context", "question"],
        )

    @staticmethod
    def format_context(sources: list) -> str:
        blocks = []
        for i, s in enumerate(sources, start=1):
            blocks.append(
                f"[{i}]《{s['doc_title']}》 | 版本:{s['version']} | 章节:{s['section']}\n{s['content']}"
            )
        return "\n\n----\n\n".join(blocks)
