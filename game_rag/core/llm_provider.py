from langchain.chat_models import init_chat_model

from base import Config, logger

_llm_instance = None


def get_llm():
    """大模型单例（OpenAI 兼容模式，默认通义千问）。"""
    global _llm_instance
    if _llm_instance is None:
        if not Config.DASHSCOPE_API_KEY:
            raise RuntimeError("未找到大模型 API Key，请设置环境变量 BAILIAN_APIKEY 或 AliApiKey，或在 config.ini 中配置 dashscope_api_key")
        _llm_instance = init_chat_model(
            f"openai:{Config.LLM_MODEL}",
            api_key=Config.DASHSCOPE_API_KEY,
            base_url=Config.DASHSCOPE_BASE_URL,
            temperature=0.1,
            timeout=60,
            max_retries=2,
        )
        logger.info(f"LLM 已创建: {Config.LLM_MODEL}")
    return _llm_instance
