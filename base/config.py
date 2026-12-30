import ast
import os
import configparser

from base.path_tools import get_abs_path


class Config:
    CONFIG_REL_NAME = "config.ini"

    def __init__(self, config_file=None):
        if config_file is None:
            config_file = get_abs_path(Config.CONFIG_REL_NAME)
        self.config = configparser.ConfigParser()
        self.config.read(config_file, encoding="utf8")

        # 日志
        self.LOG_DIR = get_abs_path(self.config.get("log", "log_dir", fallback="logs"))
        self.LOG_CONSOLE_LEVEL = self.config.getint("log", "log_console_level", fallback=20)
        self.LOG_FILE_LEVEL = self.config.getint("log", "log_file_level", fallback=20)

        # MySQL
        self.MYSQL_HOST = self.config.get("mysql", "host", fallback="127.0.0.1")
        self.MYSQL_PORT = self.config.getint("mysql", "port", fallback=3306)
        self.MYSQL_USER = self.config.get("mysql", "user", fallback="root")
        self.MYSQL_PASSWORD = self.config.get("mysql", "password", fallback="123456")
        self.MYSQL_DB = self.config.get("mysql", "database", fallback="gamerag")
        self.MYSQL_FAQ_TABLE = self.config.get("mysql", "faq_table", fallback="game_faq")
        self.MYSQL_CONV_TABLE = self.config.get("mysql", "conversation_table", fallback="conversations")

        # Redis
        self.REDIS_HOST = self.config.get("redis", "host", fallback="127.0.0.1")
        self.REDIS_PASSWORD = self.config.get("redis", "password", fallback="")
        self.REDIS_PORT = self.config.getint("redis", "port", fallback=6379)
        self.REDIS_DB = self.config.getint("redis", "db", fallback=1)
        self.REDIS_TTL = self.config.getint("redis", "ttl", fallback=180)
        self.REDIS_KEY_PREFIX = self.config.get("redis", "key_prefix", fallback="gamerag")

        # Milvus
        self.MILVUS_HOST = self.config.get("milvus", "host", fallback="127.0.0.1")
        self.MILVUS_PORT = self.config.getint("milvus", "port", fallback=19530)
        self.MILVUS_DATABASE = self.config.get("milvus", "database_name", fallback="gamerag")
        self.MILVUS_COLLECTION = self.config.get("milvus", "collection_name", fallback="gamerag_doc")

        # 数据目录
        self.DATA_DIR = get_abs_path("game_rag/data")
        self.GUIDES_DIR = get_abs_path(self.config.get("data", "guides_dir", fallback="game_rag/data/guides"))
        self.FAQ_CSV = get_abs_path(self.config.get("data", "faq_csv", fallback="game_rag/data/faq/game_faq.csv"))
        self.EVAL_FILE = get_abs_path(self.config.get("data", "eval_file", fallback="game_rag/data/eval/eval_set.jsonl"))
        # 增量入库与数据源监控
        self.INGEST_STATE_FILE = os.path.join(self.DATA_DIR, "ingest_state.json")
        self.INGEST_REPORT_FILE = get_abs_path("logs/ingest_report.json")
        self.MANIFEST_FILE = os.path.join(self.DATA_DIR, "manifest.json")
        self.SOURCES_FILE = os.path.join(self.DATA_DIR, "sources.json")
        self.WATCH_STATE_FILE = os.path.join(self.DATA_DIR, ".state", "watch_state.json")

        # 模型
        self.LLM_MODEL = self.config.get("model", "dashscope_model", fallback="qwen-plus")
        self.DASHSCOPE_BASE_URL = self.config.get("model", "dashscope_base_url", fallback="")
        self.DASHSCOPE_API_KEY = self._load_api_key()
        self.EMBEDDING_MODEL_PATH = get_abs_path(self.config.get("model", "embedding_path", fallback="models/bge-m3"))
        self.RERANK_MODEL_PATH = get_abs_path(self.config.get("model", "rerank_path", fallback="models/bge-reranker-large"))

        # 检索参数（父块 800-1200，子块 200-300）
        r = self.config["retrieval"] if self.config.has_section("retrieval") else {}
        self.PARENT_CHUNK_MIN = int(r.get("parent_chunk_min", 800))
        self.PARENT_CHUNK_MAX = int(r.get("parent_chunk_max", 1200))
        self.PARENT_CHUNK_TARGET = int(r.get("parent_chunk_target", 1000))
        self.CHILD_CHUNK_MIN = int(r.get("child_chunk_min", 200))
        self.CHILD_CHUNK_MAX = int(r.get("child_chunk_max", 300))
        self.CHILD_CHUNK_OVERLAP = int(r.get("child_chunk_overlap", 40))
        self.DENSE_TOP_K = int(r.get("dense_top_k", 20))
        self.BM25_TOP_K = int(r.get("bm25_top_k", 20))
        self.RRF_K = int(r.get("rrf_k", 60))
        self.RERANK_POOL = int(r.get("rerank_pool", 15))
        self.RERANK_TOP_N = int(r.get("rerank_top_n", 5))
        self.CANDIDATE_M = int(r.get("candidate_m", 3))
        self.RETRIEVAL_K = int(r.get("retrieval_k", 5))

        # 引用核验 / 拒答
        v = self.config["verification"] if self.config.has_section("verification") else {}
        self.VERIFY_ENABLED = v.get("enabled", "true").lower() == "true"
        self.VERIFY_SEMANTIC_THRESHOLD = float(v.get("semantic_threshold", 0.45))
        self.VERIFY_KEY_INFO_THRESHOLD = float(v.get("key_info_threshold", 0.6))
        self.VERIFY_MIN_SUPPORTED_RATIO = float(v.get("min_supported_ratio", 0.8))
        self.VERIFY_MIN_RERANK_SCORE = float(v.get("min_rerank_score", 0.15))
        self.VERIFY_REJECT_ON_NUMBER_MISMATCH = v.get("reject_on_number_mismatch", "true").lower() == "true"

        # FAQ
        f = self.config["faq"] if self.config.has_section("faq") else {}
        self.FAQ_BM25_THRESHOLD = float(f.get("bm25_threshold", 0.55))
        self.FAQ_BM25_TOP_K = int(f.get("bm25_top_k", 3))
        self.FAQ_MIN_TOKEN_OVERLAP = float(f.get("min_token_overlap", 0.5))

        # 业务
        g = self.config["app"] if self.config.has_section("app") else {}
        self.GAME_NAMES = ast.literal_eval(
            g.get("game_names", '{"genshin": "原神", "starrail": "崩坏：星穹铁道", "wukong": "黑神话：悟空"}')
        )
        self.REFUSAL_MESSAGE = g.get(
            "refusal_message",
            "抱歉，当前知识库中没有足够可靠的攻略依据来回答该问题，建议确认游戏与版本后重试，或联系人工客服。",
        )
        self.CUSTOMER_SERVICE_PHONE = g.get("customer_service_phone", "400-1234567")

        # 设备：auto → 有 CUDA 用 cuda，否则 cpu；可用环境变量 GAMERAG_DEVICE 覆盖
        dev = self.config.get("device", "device", fallback="auto").strip().lower()
        env_dev = os.getenv("GAMERAG_DEVICE", "").strip().lower()
        if env_dev:
            dev = env_dev
        if dev == "auto":
            dev = self._detect_device()
        self.DEVICE = dev

    def _load_api_key(self) -> str:
        # 1. 配置文件内直接填写了 key
        direct = self.config.get("model", "dashscope_api_key", fallback="").strip()
        if direct:
            return direct
        # 2. 依次尝试配置的环境变量名、AliApiKey、BAILIAN_APIKEY
        names = []
        env_name = self.config.get("model", "env_api_key", fallback="").strip()
        if env_name:
            names.append(env_name)
        names.extend(["AliApiKey", "BAILIAN_APIKEY"])
        for name in names:
            value = os.getenv(name)
            if value and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


Config = Config()

if __name__ == "__main__":
    print("device:", Config.DEVICE)
    print("milvus:", Config.MILVUS_HOST, Config.MILVUS_DATABASE, Config.MILVUS_COLLECTION)
    print("api key loaded:", bool(Config.DASHSCOPE_API_KEY))
    print("models:", Config.EMBEDDING_MODEL_PATH, Config.RERANK_MODEL_PATH)
