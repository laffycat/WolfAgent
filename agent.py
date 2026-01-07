# -*- coding: utf-8 -*-
"""PlayerAgent - 具有长期学习能力的狼人杀智能体"""

import os
import time
from typing import Any, Optional, Dict, List
import logging
logger = logging.getLogger(__name__)

from agentscope.agent import ReActAgent
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.formatter import DashScopeMultiAgentFormatter
from player_utils import PatchedOpenAIChatModel, normalize_content, extract_player_names, NonStreamingModelAdapter

# 导入短期记忆及长期记忆
from agentscope.memory import InMemoryMemory, Mem0LongTermMemory
from agentscope.embedding import DashScopeTextEmbedding
from mem0.vector_stores.configs import VectorStoreConfig

from game_data import GameData
from prompt_manager import PromptManager
from analyse_manager import AnalyseManager

class PlayerAgent(ReActAgent):
    """
    具有长期学习能力的狼人杀智能体功能特点：
    * 跨多局游戏的长期记忆能力
    * 反思分析
    * 长期记忆的策略库选择
    """
    def __init__(self, name: str,):
        """
        初始化PlayerAgent
        参数:
            name: agent id (多局中固定)
        """

        # 游戏状态数据 (用于system prompt及反思prompt生成)
        self._game_data = GameData()

        # 初始化提示词管理器
        self._prompt_manager = PromptManager()
        # 初始化反思分析管理器
        self._analyse_manager = AnalyseManager()

        # 初始化基础的 ReActAgent
        # 使用阿里云通义千问 API 配置
        # 请设置环境变量 DASHSCOPE_API_KEY 或在此处填入你的 API Key
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            logger.warning(
                "未找到 DASHSCOPE_API_KEY 环境变量, 请设置环境变量：\n"
                "Windows: set DASHSCOPE_API_KEY=your_api_key\n"
                "Linux/Mac: export DASHSCOPE_API_KEY=your_api_key"
            )
        agent_model_choice = os.environ.get("AGENT_MODEL", "dashscope").lower()
        if agent_model_choice == "openai":
            model = PatchedOpenAIChatModel(
                api_key=os.environ.get("OPENAI_API_KEY"),
                model_name=os.environ.get("OPENAI_MODEL", None),
                client_args={"base_url": os.environ.get("OPENAI_BASE_URL", "http://localhost:8081/v1"),
                             "timeout": 120, },
            )
        else:
            model=DashScopeChatModel(
                model_name="qwen3-max",  # 使用 qwen3-max 模型
                api_key=api_key,
            )

        long_term_memory = Mem0LongTermMemory(
            agent_name=name,
            model=NonStreamingModelAdapter(
                DashScopeChatModel(
                    model_name="qwen3-max",  # 使用 qwen3-max 模型
                    api_key=api_key
                )
            ),
            embedding_model=DashScopeTextEmbedding(
                model_name="text-embedding-v4",
                api_key=api_key,
                dimensions=1024
            ),
            vector_store_config=VectorStoreConfig(
                provider="qdrant",
                config={
                    "on_disk": True,
                    "path": f"./qdrant_data",  # 向量存储路径
                    "embedding_model_dims": 1024
                }
            ),
            long_term_memory_mode="both",  # agent_control：智能体通过工具调用自主管理长期记忆。 static_control：开发者通过编程显式控制长期记忆操作
        )
        super().__init__(
            name=name,
            sys_prompt="", # 在決定role后再注入prompt
            model=model,
            formatter=DashScopeMultiAgentFormatter(),
            memory=InMemoryMemory(),
            # 长期记忆
            long_term_memory=long_term_memory
        )

    # 进行游戏后调用
    def state_dict(self) -> dict:
        """
        获取智能体状态
        Returns:
            状态字典
        """
        state = super().state_dict()
        state["game_data"] = self._game_data.state_dict() # 游戏状态
        return state
    # 进行游戏前调用
    def load_state_dict(self, state_dict: dict, strict: bool = True) -> None:
        """
        加载智能体状态
        Args:
            state_dict: 要加载的状态字典
        """
        self._game_data.load_state_dict(state_dict.get("game_data", {})) # 加载游戏状态
        super().load_state_dict(state_dict, strict)
        self.memory.content = [] # 清空短期记忆避免过多

    async def __call__(self, *args, **kwargs) -> Msg:
        """
        agent被直接调用时执行的函数
        """
        # 调用父类 call
        return await super().__call__(*args, **kwargs)
    async def observe(self, msg: Msg | list[Msg] | None) -> None:
        """
        将向此agent说的消息加入到memory中
        Args:
            msg: 要加入memory的消息
        """
        if msg is None:
            return
        # 将单个消息转换为列表
        messages = [msg] if isinstance(msg, Msg) else msg
        for message in messages:
            # 调用父类 observe
            await super().observe(message)
            # 提取和分析信息
            await self._analyze_message(message)
    async def reply(self, msg: Optional[Msg] = None, **kwargs: Any) -> Msg:
        """
        回复, 并检查回复长度与时间, 处理Moderator反思消息
        Args:
            msgx: 消息
            **kwargs: 其他参数
        Returns:
            回复的消息
        """
        # 开始计时
        start_time = time.time()
        try:
            if msg and hasattr(msg, 'content'):
                sender = msg.name if hasattr(msg, 'name') else "Unknown"
                # 处理来自Moderator的反思消息
                if sender == "Moderator":
                    input_text = normalize_content(msg.content)
                    # game里让agent反思是直接call, call里先触发reply再触发其他agent的observe,
                    # 不触发自身observe, 所以反思写在这
                    if "reflection" in input_text.lower() or "反思" in input_text:
                        await self._reflection()
                        # 反思完后不调用父类 reply, 直接结束, 以反思分析的prompt取代来让agent reply
                        return
            # 调用父类 reply
            result = await super().reply(msg, **kwargs)
            # 结束计时
            end_time = time.time() - start_time
            # 获取响应内容和长度
            response_content = result.content if hasattr(result, 'content') else str(result)
            response_length = len(response_content)
            # 检查回复长度与时间
            # self._check_response(end_time, response_length, response_content)
            return result
        except Exception as e:
            end_time = time.time() - start_time
            print(f"[{self.name}] 回复出错（耗时 {end_time:.2f}s）: {e}")
            raise

    # observe函数里调用
    async def _analyze_message(self, msg: Msg) -> None:
        """
        分析消息内容以生成system prompt及用于分析的内容
        Args:
            msgx: 消息
        """
        content = normalize_content(msg.content) if hasattr(msg, 'content') else str(msg)
        sender = msg.name if hasattr(msg, 'name') else "Unknown"
        # 只处理来自法官的消息
        if sender != "Moderator": return

        role_changed = False
        # 游戏开始
        if "a new game is starting" in content.lower() or "新的一局游戏开始" in content:
            # 从消息中提取存活玩家
            alive = extract_player_names(content)
            # 更新回合数及角色
            self._game_data.update_game_state(alive, [], 0)
        # 角色分配
        if "your role is" in content.lower() or "你的角色是" in content:
            role = None
            if "werewolf" in content.lower() or "狼人" in content:
                role = "werewolf"
            elif "seer" in content.lower() or "预言家" in content:
                role = "seer"
            elif "witch" in content.lower() or "女巫" in content:
                role = "witch"
            elif "hunter" in content.lower() or "猎人" in content:
                role = "hunter"
            elif "villager" in content.lower() or "村民" in content:
                role = "villager"
            if role:
                # 注入反思及策略
                await self._start_game()
                self._game_data.set_my_role(role)
                # 使用提示词管理器动态组装提示词（传入agent_id, 角色和游戏阶段）
                self._sys_prompt = self._prompt_manager.get_system_prompt(self.name, role, self._game_data.get_game_phase())
        # 夜晚结果
        if "has been eliminated" in content.lower() or "被淘汰的玩家有" in content:
            old_round = self._game_data.get_current_round()
            # 从消息中提取死亡玩家并更新死亡及存活玩家
            alive = self._game_data.get_alive_players()
            dead = self._game_data.get_dead_players()
            dead.extend(extract_player_names(content))
            alive = [p for p in alive if p not in dead]
            # 更新回合数及角色
            self._game_data.update_game_state(alive, dead, old_round + 1)
            # 使用提示词管理器动态组装提示词（传入agent_id, 角色和游戏阶段）
            role = self._game_data.get_my_role()
            phase = self._game_data.get_game_phase()
            self._sys_prompt = self._prompt_manager.get_system_prompt(self.name, role, phase)
        # 投票结果
        if ("the voting result is" in content.lower() and "has been voted out" in content.lower()) or ("投票结果为" in content and "被淘汰" in content):
            old_round = self._game_data.get_current_round()
            # 从消息中提取死亡玩家并更新死亡及存活玩家
            alive = self._game_data.get_alive_players()
            dead = self._game_data.get_dead_players()
            dead.extend(extract_player_names(content))
            alive = [p for p in alive if p not in dead]
            # 更新回合数及角色
            self._game_data.update_game_state(alive, dead, old_round)
            # 使用提示词管理器动态组装提示词（传入agent_id, 角色和游戏阶段）
            role = self._game_data.get_my_role()
            phase = self._game_data.get_game_phase()
            self._sys_prompt = self._prompt_manager.get_system_prompt(self.name, role, phase)
        # 追踪游戏结果
        if "win" in content.lower() or "获胜" in content or "胜" in content:
            self._record_game_result(content)

    def _record_game_result(self, message: str) -> None:
        """
        记录游戏结果, 用于反思分析prompt
        Args:
            message: 包含结果的消息
        """
        my_role = self._game_data.get_my_role()
        if not my_role: return
        # 判断是否获胜
        won = False
        if "win" in message.lower() or "获胜" in message or "胜" in message:
            if my_role == "werewolf":
                won = "werewolves win" in message.lower() or "狼人获胜" in message or "狼人胜" in message
            else:
                won = "villagers win" in message.lower() or "村民获胜" in message or "村民胜" in message
        # 使用 Memory 模块记录游戏结果
        self._game_data.record_game_result(won, my_role)

    # ====================== 分析 ======================
    async def _reflection(self) -> None:
        """反思分析"""
        game_data = self._game_data
        # 反思prompt
        reflect_prompt = self._analyse_manager.get_reflect_prompt(
            total_games=game_data.get_total_games(),
            total_wins=game_data.get_total_wins(),
            role=game_data.get_my_role(),
            won=game_data.isWon,
            game_round=game_data.get_current_round(),
            survived=self.name in game_data.get_alive_players(),
        )
        # 向自己发送反思分析消息
        memory_msg = Msg(
            name=f"{self.name}_analyse_assistant", # 加入自己的名字, 防止与其他agent同名
            content=reflect_prompt,
            role="assistant"
        )
        result = await self.reply(memory_msg)
        self._game_data.set_reflect_content(normalize_content(result.content)) # 把反思内容存到game_data, 然后存进checkpoints

    async def _start_game(self) -> None:
        """注入反思到短期记忆, 注入策略库到长期记忆"""
        # 如果长期记忆中没有其中一个角色的策略库
        retrieve = await self.long_term_memory.retrieve(
            [Msg("assistant", "狼人-深藏狼策略库", "assistant")],
        )
        if not retrieve:
            self._sys_prompt = self._prompt_manager.background
            # 短期记忆不记录注入策略库的过程, 注入完毕后重置短期记忆到注入前的状态
            state_dic = self.memory.state_dict()
            await self.memory.clear()
            # 遍历策略库每个角色的策略导入到long term memory中
            for stragety in self._prompt_manager.strategy:
                msg = Msg(
                    name=f"{self.name}_analyse_assistant",
                    content=stragety,
                    role="assistant"
                )
                await self(msg)
                await self.memory.clear()
            # 最后导入策略库使用注意到long term memory中
            msg = Msg(
                name=f"{self.name}_analyse_assistant",
                content=self._prompt_manager.strategy_tips,
                role="assistant"
            )
            await self(msg)
            await self.memory.clear()
            self.memory.load_state_dict(state_dic)
        # 如果存在反思
        if self._game_data.get_reflect_content():
            # observe上局的反思结果
            memory_msg = Msg(
                name=f"{self.name}",
                content=self._game_data.get_reflect_content(),
                role="assistant"
            )
            await self.observe(memory_msg)

    # ==================== 性能统计 ====================
    def _check_response(self, response_time: float, response_length: int, content: str) -> None:
        """检查回复长度与时间"""
        issues = []
        # 检查响应时间
        if response_time > 30:
            issues.append(f"响应超时：{response_time:.2f}s > 30s")
        elif response_time > 25:
            issues.append(f"响应接近超时：{response_time:.2f}s")
        # 检查响应长度
        if response_length > 2048:
            issues.append(f"响应超长：{response_length} > 2048 字符")
        elif response_length > 1800:
            issues.append(f"响应接近超长：{response_length} 字符")
        # 输出警告
        if issues:
            print(f"\n{'='*60}")
            print(f"[警告] [{self.name}] 性能警告：")
            for issue in issues:
                print(f"       {issue}")
            print(f"       响应内容：{str(content)[:50]}...")
            print(f"{'='*60}\n")
