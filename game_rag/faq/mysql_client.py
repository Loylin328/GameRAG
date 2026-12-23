"""MySQL 访问层：自动建库、建表、FAQ 导入与对话历史存储（线程安全）。"""

import csv
import threading
import traceback
from typing import List, Optional

import pymysql

from base import Config, logger


class MysqlClient:
    def __init__(self):
        self._lock = threading.RLock()
        self._ensure_database()
        self.conn = self._connect(with_db=True)
        self.cur = self.conn.cursor()
        self.init_tables()

    def _connect(self, with_db: bool = True):
        kwargs = dict(
            host=Config.MYSQL_HOST,
            port=Config.MYSQL_PORT,
            user=Config.MYSQL_USER,
            password=Config.MYSQL_PASSWORD,
            charset="utf8mb4",
            autocommit=False,
        )
        if with_db:
            kwargs["database"] = Config.MYSQL_DB
        return pymysql.connect(**kwargs)

    def _ensure_database(self):
        conn = self._connect(with_db=False)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{Config.MYSQL_DB}` "
                    "DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            conn.commit()
        finally:
            conn.close()

    def check_and_reconnect(self):
        try:
            self.conn.ping(reconnect=True)
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            self.conn = self._connect(with_db=True)
            self.cur = self.conn.cursor()

    def init_tables(self):
        with self._lock:
            self.check_and_reconnect()
            self.cur.execute(f"""
                CREATE TABLE IF NOT EXISTS `{Config.MYSQL_FAQ_TABLE}` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    game_id VARCHAR(64) NOT NULL,
                    version VARCHAR(32) NOT NULL DEFAULT 'all',
                    question VARCHAR(512) NOT NULL,
                    answer TEXT NOT NULL,
                    category VARCHAR(128) DEFAULT '',
                    source VARCHAR(255) DEFAULT '',
                    UNIQUE KEY uk_game_question (game_id, question)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            self.cur.execute(f"""
                CREATE TABLE IF NOT EXISTS `{Config.MYSQL_CONV_TABLE}` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    session_id VARCHAR(64) NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    game_id VARCHAR(64) DEFAULT '',
                    version VARCHAR(32) DEFAULT '',
                    match_type VARCHAR(32) DEFAULT '',
                    refused TINYINT DEFAULT 0,
                    sources JSON NULL,
                    timestamp DATETIME NOT NULL,
                    INDEX idx_session_id (session_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            self.conn.commit()

    # ---------- FAQ ----------
    def import_faq_csv(self, csv_path: str) -> int:
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        with self._lock:
            self.check_and_reconnect()
            self.cur.execute(f"DELETE FROM `{Config.MYSQL_FAQ_TABLE}`")
            sql = f"""INSERT INTO `{Config.MYSQL_FAQ_TABLE}`
                      (game_id, version, question, answer, category, source)
                      VALUES (%s, %s, %s, %s, %s, %s)"""
            self.cur.executemany(sql, [
                (
                    (r.get("game_id") or "all").strip(),
                    (r.get("version") or "all").strip(),
                    (r.get("question") or "").strip(),
                    (r.get("answer") or "").strip(),
                    (r.get("category") or "").strip(),
                    (r.get("source") or "").strip(),
                )
                for r in rows
            ])
            self.conn.commit()
        logger.info(f"FAQ 导入完成: {len(rows)} 条")
        return len(rows)

    def fetch_all_faqs(self) -> List[dict]:
        with self._lock:
            self.check_and_reconnect()
            self.cur.execute(
                f"SELECT id, game_id, version, question, answer, category, source "
                f"FROM `{Config.MYSQL_FAQ_TABLE}` ORDER BY id"
            )
            cols = [d[0] for d in self.cur.description]
            return [dict(zip(cols, row)) for row in self.cur.fetchall()]

    def fetch_faq_answer(self, question: str, game_id: Optional[str] = None) -> Optional[str]:
        with self._lock:
            self.check_and_reconnect()
            if game_id:
                self.cur.execute(
                    f"SELECT answer FROM `{Config.MYSQL_FAQ_TABLE}` "
                    f"WHERE question = %s AND game_id IN (%s, 'all') LIMIT 1",
                    (question, game_id),
                )
            else:
                self.cur.execute(
                    f"SELECT answer FROM `{Config.MYSQL_FAQ_TABLE}` WHERE question = %s LIMIT 1",
                    (question,),
                )
            row = self.cur.fetchone()
            return row[0] if row else None

    # ---------- 对话历史 ----------
    def add_conversation(self, session_id, question, answer, game_id, version, match_type, refused, sources_json):
        with self._lock:
            self.check_and_reconnect()
            try:
                self.cur.execute(
                    f"""INSERT INTO `{Config.MYSQL_CONV_TABLE}`
                        (session_id, question, answer, game_id, version, match_type, refused, sources, timestamp)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())""",
                    (session_id, question, answer, game_id, version, match_type, int(bool(refused)), sources_json),
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                logger.error(f"写入对话历史失败: {traceback.format_exc()}")

    def get_history(self, session_id: str, limit: int = 5) -> List[dict]:
        with self._lock:
            self.check_and_reconnect()
            self.cur.execute(
                f"""SELECT question, answer, game_id, version, match_type, refused
                    FROM `{Config.MYSQL_CONV_TABLE}` WHERE session_id = %s
                    ORDER BY id DESC LIMIT %s""",
                (session_id, limit),
            )
            rows = self.cur.fetchall()
            history = [
                {"question": r[0], "answer": r[1], "game_id": r[2], "version": r[3],
                 "match_type": r[4], "refused": bool(r[5])}
                for r in rows
            ]
            return history[::-1]

    def clear_history(self, session_id: str) -> bool:
        with self._lock:
            self.check_and_reconnect()
            try:
                self.cur.execute(
                    f"DELETE FROM `{Config.MYSQL_CONV_TABLE}` WHERE session_id = %s",
                    (session_id,),
                )
                self.conn.commit()
                return True
            except Exception:
                self.conn.rollback()
                logger.error(f"清除对话历史失败: {traceback.format_exc()}")
                return False

    def close(self):
        try:
            with self._lock:
                self.cur.close()
                self.conn.close()
        except Exception:
            pass
