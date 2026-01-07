"""GameData - 游戏数据记录"""

from typing import Dict, List, Optional
import time

class GameData:
    """游戏数据记录"""
    
    def __init__(self):
        """初始化游戏数据"""
        # 单局数据
        self.my_role: Optional[str] = None
        self.game_round: int = 0
        self.alive_players: List[str] = []
        self.dead_players: List[str] = []
        self.isWon: bool = False

        # 跨局数据
        # 游戏统计
        self.total_games: int = 0
        self.total_wins: int = 0
        
        # 角色表现
        self.role_stats: Dict[str, dict] = {}
        # 格式: {"werewolf": {"games": 10, "wins": 6}}

        # 游戏反思内容
        self.reflect_content = ""
    
    # === 游戏结果 ===
    def record_game_result(self, won: bool, role: str) -> None:
        """
        记录游戏结果
        Args:
            won: 是否获胜
            role: 角色名称
        """
        self.total_games += 1
        if won:
            self.total_wins += 1
        
        # 更新角色统计
        if role not in self.role_stats:
            self.role_stats[role] = {"games": 0, "wins": 0}
        
        self.role_stats[role]["games"] += 1
        if won:
            self.role_stats[role]["wins"] += 1
        
        self.isWon = won
    
    # === 游戏数据管理 ===
    
    def set_my_role(self, role: str) -> None:
        """
        设置我的角色
        Args:
            role: 角色名称 (werewolf/seer/witch/hunter/villager)
        """
        self.my_role = role
    
    def update_game_state(self, alive: List[str], dead: List[str], round_num: int) -> None:
        """
        更新游戏状态
        Args:
            alive: 存活玩家列表
            dead: 已死玩家列表
            round_num: 当前回合数
        """
        self.alive_players = alive.copy()
        self.dead_players = dead.copy()
        self.game_round = round_num
    
    def get_game_phase(self) -> str:
        """
        获取游戏阶段
        Returns:
            游戏阶段 (早期/中期/后期)
        """
        # 基于存活人数判断
        alive_count = len(self.alive_players)
        
        if alive_count > 7:
            phase = "早期"
        elif alive_count > 4:
            phase = "中期"
        else:
            phase = "后期"
        return phase
    
    def get_alive_players(self) -> List[str]:
        """
        获取存活玩家列表
        Returns:
            存活玩家列表
        """
        return self.alive_players.copy()
    
    def get_dead_players(self) -> List[str]:
        """
        获取已死玩家列表
        Returns:
            已死玩家列表
        """
        return self.dead_players.copy()
    
    def get_my_role(self) -> Optional[str]:
        """
        获取我的角色
        Returns:
            角色名称
        """
        return self.my_role
    
    def get_current_round(self) -> int:
        """
        获取当前回合数
        Returns:
            回合数
        """
        return self.game_round
    
    def set_reflect_content(self, content) -> None:
        """
        设置反思内容
        Args:
            content: 反思内容
        """
        self.reflect_content = content

    def get_reflect_content(self) -> str:
        """
        获取反思内容
        Returns:
            反思内容
        """
        return self.reflect_content
    # === 统计查询 ===
    
    def get_win_rate(self) -> float:
        """
        获取总体胜率
        
        Returns:
            胜率 (0-1)
        """
        if self.total_games == 0:
            return 0.0
        return self.total_wins / self.total_games
    
    def get_role_win_rate(self, role: str) -> float:
        """
        获取角色胜率
        
        Args:
            role: 角色名称
            
        Returns:
            角色胜率 (0-1), -1 为无数据
        """
        if role not in self.role_stats:
            return -1.0
        
        stats = self.role_stats[role]
        if stats["games"] == 0:
            return 0.0
        
        return stats["wins"] / stats["games"]
    
    def get_total_games(self) -> int:
        """
        获取总游戏数
        
        Returns:
            总游戏数
        """
        return self.total_games
    
    def get_total_wins(self) -> int:
        """
        获取总胜利数
        
        Returns:
            总胜利数
        """
        return self.total_wins
    
    def state_dict(self) -> dict:
        """
        状态（仅长期记忆）
        
        Returns:
            状态字典
        """
        return {
            "total_games": self.total_games,
            "total_wins": self.total_wins,
            "role_stats": self.role_stats,
            "reflect_content": self.reflect_content,
        }
    
    def load_state_dict(self, state: dict) -> None:
        """
        从字典恢复
        
        Args:
            data: 序列化的数据
        """
        # 恢复基本统计
        self.total_games = state.get("total_games", 0)
        self.total_wins = state.get("total_wins", 0)
        self.role_stats = state.get("role_stats", {})
        self.reflect_content = state.get("reflect_content", "")
    