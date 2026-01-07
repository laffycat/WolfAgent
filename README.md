# 狼人杀 Agent 挑战赛智能体实现方案

## 1. 项目背景

本项目为 **“狼人杀 Agent 挑战赛”** 提供的一套智能体实现方案。基于 **AgentScope 1.0 多智能体框架**，我们设计并实现了一个可参与 **九人制狼人杀** 的 AI 玩家，能够在多轮、多局的对抗环境中进行语言博弈、策略推理与自我进化。

本赛题并非单轮静态推理，而是一个 **多轮动态博弈 + 累积学习** 的复杂环境，。

## 2. 环境准备

需要的依赖：

```bash
pip install agentscope mem0ai numpy pydantic
```

长期记忆使用text-embedding模型:

```
text-embedding-v4
```
3.适配main.py脚本注意，由于长期记忆的设置，本agent目前只针对9人制狼人杀的一个角色。
如果在同局比赛中添加超过一个（n>1）本agent会报错！！！(RuntimeError: Storage folder  is already accessed by another instance of Qdrant client. If you require concurrent access, use Qdrant server instead.)
```
    # Prepare 9 players, only one is our agent
    players = [get_official_agents(f"Player{_ + 1}") for _ in range(8)]
    from agent import PlayerAgent
    players.append(PlayerAgent(name="Player9"))
```
同时要保证~/.mem0/文件夹下没有其他进程调用mem0ai 锁，如果其他进程也使用了mem0ai 模块 需要在运行前添加环境变量临时更改改变 mem0 的 home 目录的位置


## 3. 技术实现与比赛合规性说明

本项目的实现 **完全符合比赛技术规范**，关键点如下：

### 3.1 框架与模型约束

- **基础框架**：AgentScope 1.0
- **Agent 类型**：继承自 `ReActAgent`
- **模型底座**：
 - 默认使用 `qwen3-max`（DashScopeChatModel）
 - 未引入任何额外或非比赛允许模型

### 3.2 PlayerAgent 接口实现

智能体核心类为 `PlayerAgent`，位于：

```
agent.py
```

其核心职责包括：
- 通过 `observe` 感知环境消息（法官 / 其他玩家）
- 通过 `reply` 生成符合比赛格式与约束的输出
- 由父类 `__call__` 统一调度整体执行流程

> **说明**：
> * 比赛环境通过 `await agent(msg)` 调用智能体
> * `__call__` 由父类负责流程管理
> * `reply` 专注于模型调用、性能控制与策略逻辑

### 3.3 结构化输出支持

- 支持基于 `BaseModel` 的结构化输出（原版 `structured_model.py`）
- 确保以下关键动作的 **语义可解析性与执行精度**：
 * 投票（Voting）
 * 查验（Seer）
 * 使用药水（Witch）
 * 夜晚行动等

## 4. 项目运行与调用方式（比赛环境）

### 4.1 Agent 创建方式

在比赛主程序中，通过如下方式创建智能体实例：

```python
from agent import PlayerAgent

players.append(PlayerAgent(name="Player1"))
```

### 4.2 对局中调用方式（示例）

在游戏调度逻辑中，Agent 通过 `__call__` 接口被统一调度，例如：

```python
res = await players.werewolves[idx](
    structured_model=DiscussionModel,
)
```

- 比赛环境负责：
 * 消息分发
 * 回合推进
 * 结果判定
- Agent 仅专注于：
 * 理解输入信息
 * 生成合法、合规的行动与发言

## 5. 项目结构说明

核心目录结构如下（省略缓存文件）：

```
├── agent.py                 # PlayerAgent 核心实现
├── analyse_manager.py       # 反思与分析模块
├── game_data.py             # 游戏数据记录模块
├── player_utils.py          # PlayerAgent工具函数
├── prompt_manager.py        # 分层提示词管理模块

├── utils.py                 # 公共工具函数（比赛接口）
├── structured_model.py      # 结构化输出定义（比赛接口）
├── main.py                  # 比赛入口（比赛接口）
├── game.py                  # 游戏环境逻辑（比赛接口）

├── checkpoints/             # 智能体状态存档
└── qdrant_data/             # 长期记忆存储
```
