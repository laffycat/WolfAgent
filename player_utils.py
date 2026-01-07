"""PlayerAgent的工具函数"""

from typing import Any
from collections import defaultdict
import asyncio
import inspect
from types import SimpleNamespace
import re
from agentscope.model import ChatModelBase

from agentscope.model import OpenAIChatModel as ASOpenAIChatModel
from typing import List, Dict, Any, ClassVar
from openai import APIError
import time
import asyncio
import re
import json

# 定义 RPM
RPM10_ifgoogle = 10
is_glm_model = 0

class PatchedOpenAIChatModel(ASOpenAIChatModel):
    """用于本地部署模型的ChatModel"""
    # 配置参数
    disable_thinking_for_glm: ClassVar[bool] = True
    glm_nothink_suffix: ClassVar[str] = "/nothink"
    # Class 变量
    rpm: ClassVar[int] = RPM10_ifgoogle
    _lock: ClassVar[asyncio.Lock] = asyncio.Lock()
    _last_ts: ClassVar[float] = 0.0

    @classmethod
    async def _respect_rpm(cls) -> None:
        """限速"""
        if cls.rpm <= 0:
            return
        min_interval = 60.0 / cls.rpm
        async with cls._lock:
            now = time.monotonic()
            wait = cls._last_ts + min_interval - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            cls._last_ts = now

    async def __call__(self, messages: List[Dict[str, Any]], **kwargs):
        fixed_messages: List[Dict[str, Any]] = []

        # 修复 Content
        for m in messages:
            content = m.get("content")
            # 如果content是list，提取成一个字符串
            if isinstance(content, list):
                text_parts = []
                for p in content:
                    if isinstance(p, dict):
                        t = p.get("type")
                        if t in ("tool_use", "tool_result"):
                            text_parts.append(json.dumps(p, ensure_ascii=False))
                        elif "text" in p and p["text"] is not None:
                            text_parts.append(str(p["text"]))
                    elif isinstance(p, str):
                        text_parts.append(p)
                new_content = "\n".join(text_parts) if text_parts else ""
                fixed_messages.append({**m, "content": new_content})
            else:
                if content is None:
                    fixed_messages.append({**m, "content": ""})
                else:
                    new_content = str(content)
                    fixed_messages.append(m)
                    
                # 注入 No-Thinking 配置
                should_add_nothink = (
                    self.disable_thinking_for_glm and
                    is_glm_model and
                    m["role"] == "user"
                )
                if should_add_nothink and new_content:
                    if not new_content.strip().endswith(self.glm_nothink_suffix):
                        print("添加nothink")
                        new_content = f"{new_content} {self.glm_nothink_suffix}".strip()

                fixed_messages.append({**m, "content": new_content})

        # 处理 extra_body
        if is_glm_model and self.disable_thinking_for_glm:
            if "extra_body" not in kwargs:
                kwargs["extra_body"] = {}

            # 使用 GLM 官方推荐的配置方式
            kwargs["extra_body"].update({
                "thinking_config": {
                    "include_thoughts": False,
                    "type": "disabled"  # 禁用思考
                }
            })

            # 设置chat_template
            if "chat_template" not in kwargs["extra_body"]:
                kwargs["extra_body"]["chat_template"] = "glm-4.5-nothink"
        
        # 主动限速
        await self._respect_rpm()

        max_retries = 5
        default_backoff = 2.0

        # 调用父类call, 处理429错误
        for attempt in range(max_retries):
            try:
                # 传入处理过的kwargs
                return await super().__call__(fixed_messages, **kwargs)

            except APIError as e:
                status = getattr(e, "status_code", None)
                if status == 429 and attempt < max_retries - 1:

                    # 解析 429
                    wait_time = 0.0
                    error_msg = str(e)
                    if hasattr(e, "body") and isinstance(e.body, dict):
                        body_msg = e.body.get("message")
                        if not body_msg and "error" in e.body:
                            body_msg = e.body["error"].get("message")
                        if body_msg:
                            error_msg = str(body_msg)

                    match = re.search(r"Please retry in ([\d\.]+)s", error_msg)
                    if match:
                        try:
                            server_wait = float(match.group(1))
                            wait_time = server_wait + 5.0
                            print(
                                f"[Smart RateLimit] Google 要求等待 {server_wait:.2f}s, 强制物理等待 {wait_time:.2f}s"
                            )
                        except ValueError:
                            wait_time = 0.0

                    if wait_time <= 0:
                        wait_time = default_backoff
                        print(f"[RateLimit] 普通 429, 强制物理等待 {wait_time:.1f}s")
                        default_backoff *= 2

                    # 强制物理时间等待
                    await asyncio.to_thread(time.sleep, wait_time)

                    continue

                # 其他错误则抛出，方便调试
                raise

def _blocks_to_text(content) -> str:
    """
    将 ChatResponse.content 转换为字符串。
    适配几种常见结构 (Block): TextBlock / dict / 简单 str。
    Args:
        content: 任意类型的ChatResponse content
    Returns:
        字符串
    """
    # 如果本身就是字符串则直接返回
    if isinstance(content, str):
        return content

    pieces: list[str] = []

    # 情況1: 列表
    if isinstance(content, (list, tuple)):
        for block in content:
            # 若是字符串
            if isinstance(block, str):
                pieces.append(block)
                continue

            # 若有text 属性
            if hasattr(block, "text"):
                txt = getattr(block, "text")
                # 若text里有value
                if hasattr(txt, "value"):
                    pieces.append(str(txt.value))
                else:
                    pieces.append(str(txt))
                continue

            # 若是dict {"text": "..."} 或 {"text": {"value": "..."}}
            if isinstance(block, dict):
                txt = block.get("text")
                if isinstance(txt, dict) and "value" in txt:
                    pieces.append(str(txt["value"]))
                elif txt is not None:
                    pieces.append(str(txt))
                continue

            # 列表的其他情況, 整体转成字符串
            pieces.append(str(block))

        return "".join(pieces)

    # 其他情況, 整体转成字符串
    return str(content)


class NonStreamingModelAdapter(ChatModelBase):
    """
    用于长期记忆model，防止因流式输出时返回async generator而拿不到content。
    把可能流式返回 (AsyncGenerator[ChatResponse]) 的模型包一层，
    变成一次性返回 SimpleNamespace(content=纯文本字符串)，
    方便 mem0 / AgentScopeLLM 使用。
    """

    def __init__(self, inner):
        # 父类不传参数，避免不兼容
        try:
            super().__init__()
        except TypeError:
            pass
        self._inner = inner # 实际使用的模型

    # 获取属性时获取实际模型的属性
    def __getattr__(self, name):
        return getattr(self._inner, name)

    # 覆写原Model的call
    async def __call__(self, *args, **kwargs):
        # print("[NonStreamingModelAdapter] __call__", args, kwargs)

        # 获取原始返回值
        resp = self._inner(*args, **kwargs)
        print("[Adapter] inner raw type:", type(resp))

        # 情況1: 流式输出 AsyncGenerator[ChatResponse]
        if inspect.isasyncgen(resp) or hasattr(resp, "__aiter__"):
            last_text = ""
            async for chunk in resp:
                # 若是 ChatResponse, 则直接获取content
                if hasattr(chunk, "content"):
                    last_text = _blocks_to_text(chunk.content)
                # 若是 dict 形式
                elif isinstance(chunk, dict) and "content" in chunk:
                    last_text = _blocks_to_text(chunk["content"])
                else:
                    # 流式输出的其他情況, 直接转字符串
                    last_text = str(chunk)

            print("[Adapter] final streamed text:", last_text[:200])
            return SimpleNamespace(content=last_text)

        # 情況2: 非流式，可 await 的普通调用
        if inspect.isawaitable(resp):
            resp = await resp
            print("[Adapter] awaited resp type:", type(resp))

            # 若是 ChatResponse, 则直接获取content
            if hasattr(resp, "content"):
                text = _blocks_to_text(resp.content)
                return SimpleNamespace(content=text)

            # 若是 dict 形式
            if isinstance(resp, dict):
                if "content" in resp:
                    text = _blocks_to_text(resp["content"])
                elif "choices" in resp:
                    # OpenAI-style
                    text = resp["choices"][0]["message"]["content"]
                else:
                    text = str(resp)
                return SimpleNamespace(content=text)

            # 非流式的其他情況, 直接转字符串
            return SimpleNamespace(content=str(resp))

        # 其他情況, 直接转字符串
        return SimpleNamespace(content=str(resp))

def normalize_content(content: Any) -> str:
    """
    将 Msg.content 转换为字符串：
    Args:
        content: 任意类型的消息content
    Returns:
        字符串
    """
    # content 是多段结构（常见于 tool_use / tool_result）
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, dict):
                # OpenAI / vLLM 风格：{"type": "text", "text": "..."}
                if "text" in p and p["text"] is not None:
                    parts.append(str(p["text"]))
                else:
                    # tool_use / tool_result / 其它 dict，直接 json 一下
                    parts.append(json.dumps(p, ensure_ascii=False))
            else:
                parts.append(str(p))
        return "\n".join(parts)

    # 单个 dict
    if isinstance(content, dict):
        if "text" in content and content["text"] is not None:
            return str(content["text"])
        return json.dumps(content, ensure_ascii=False)

    # None
    if content is None:
        return ""

    # 已经是简单类型
    return str(content)

def extract_player_names(sentence: str) -> List[str]:
    """
    根据指定的格式，从给定的句子中提取agent id列表。
    """
    # 删除句字中的空格
    sentence = ' '.join(sentence.strip().split())
    # 定义patterns
    patterns = [
        r"新的一局游戏开始，参与玩家包括：(.+?)。现在为每位玩家重新随机分配身份，并私下告知各自身份。",
        r"天亮了，请所有玩家睁眼。昨晚被淘汰的玩家有：(.+?)。",
        r"投票结果为.+?，(.+?) 被淘汰。",
        r"A new game is starting, the players are: (.+?). Now we randomly reassign the roles to each player and inform them of their roles privately.",
        r"The day is coming, all players open your eyes. Last night, the following player\(s\) has been eliminated: (.+?).",
        r"The voting result is .+?. So (.+?) has been voted out."
    ]
    players_str = None
    # 遍历每个patterns直到符合
    for pattern in patterns:
        match = re.search(pattern, sentence)
        if match:
            players_str = match.group(1).strip()
            break
    if not players_str:
        return []  # 无匹配结果

    # 提取agent id, 移除" and"并以", "分割
    # 格式: "Player1", "Player1, Player2", "Player1, Player2, and Player3"
    players_str = players_str.replace(" and ", ", ")
    players = [p.strip() for p in players_str.split(",") if p.strip()]

    return players