# TTP 与 VLM 模型选型设计

## 1. 目标

当前系统不再把用户假定为“懂骨骼、懂 IK、懂镜头参数”的专业人员，而是把用户视为：

- 能描述动作意图
- 能判断结果是否符合创作目的
- 但不愿意承担专业姿态构造过程

因此，本阶段系统的目标是：

> 让用户只负责“描述人物此刻在做什么”，而由系统负责把自然语言转化为可编辑的单人物关键帧姿态。

这里的关键帧暂时只处理：

- 单人物
- 单关键帧
- 人体姿态
- 可选参考图
- 后续 `VRM` 预览

不处理：

- 多人物交互
- 复杂场景搭建
- 表情系统
- 长时动作序列

---

## 2. 核心判断

### 2.1 为什么必须引入 TTP / VLM

如果让用户直接编辑骨骼、关节旋转和 IK 目标，那么系统仍然把复杂度转嫁给了用户。

这与项目目标相悖。

因此更合理的路径是：

- 用户输入自然语言
- 模型生成姿态初稿
- 系统自动完成标准化、重定向和约束修正
- 用户只做少量高层纠偏

也就是说：

> `TTP` 不是“附加功能”，而是当前产品成立的必要条件。

### 2.2 为什么关注 VLM 融合趋势

近期研究的一个积极变化是：

- `text-to-pose` 不再完全作为孤立任务存在
- 越来越多方法把文本、图像、姿态理解和姿态编辑放到统一多模态框架里

这意味着后续系统不一定需要维护大量彼此耦合的模块：

- 一个模型负责文本理解
- 一个模型负责姿态生成
- 一个模型负责图像参考理解
- 一个模型负责编辑建议

如果能选择合适的统一多模态模型，就能显著降低系统复杂度。

---

## 3. 选型标准

模型选型以“是否适合本项目”而不是“论文是否新”作为判断标准。

### 3.1 必要条件

- 开源
- 能本地部署
- 对单人物姿态任务友好
- 能输出或映射到 `3D humanoid pose`
- 允许落地为结构化结果，而不是只有黑盒图片

### 3.2 强偏好条件

- 显式支持文本到姿态生成
- 支持图像 / 草图 / 参考图联合输入
- 支持姿态编辑或 refinement
- 有明确 license
- 有代码与推理入口

### 3.3 工程侧判断指标

- 模型是否可作为 `seed provider`
- 模型是否可作为 `reasoner / refiner`
- 是否容易映射到当前 canonical `22-joint` 骨架
- 是否需要大体量 `LLM/VLM`
- 是否适合在单卡环境下运行

---

## 4. 当前候选路线

## 4.1 `text-to-pose`（clement-bonnet）

定位：

- 直接作为单人物姿态种子生成器
- 更像“专用 TTP 模块”，不是大一统 VLM

优点：

- 官方代码公开
- `MIT` license
- 有明确的文本到姿态工作流
- 非常贴近当前“单人物关键帧姿态种子”需求
- 模型相对聚焦，系统复杂度低

缺点：

- 不是统一多模态协作框架
- 对复杂抽象语义、画面语境和参考图协同能力有限
- 更适合 `seed`，不适合单独承担最终交互层

项目判断：

> 这是很好的轻量 fallback，但在当前架构里不再作为主路线。

官方来源：

- 论文：<https://arxiv.org/abs/2411.12872>
- 代码：<https://github.com/clement-bonnet/text-to-pose>

## 4.2 `UniPose`

定位：

- 统一多模态姿态理解 / 生成 / 编辑框架
- 更适合做高层“姿态协作助手”

优点：

- 官方代码公开
- `Apache-2.0` license
- 明确支持统一多模态姿态任务
- 路线与项目中长期方向高度一致
- 很适合作为 `VLM pose copilot`

缺点：

- 系统更重
- 基于 `llava-v1.6-mistral-7b` 等组件，推理成本高于专用 TTP 模块
- 工程集成复杂度也更高

项目判断：

> 这是当前最适合作为第一代主 provider 的方向，因为它能同时覆盖 generation 与 editing 语义。

官方来源：

- 论文：<https://openaccess.thecvf.com/content/CVPR2025/html/Li_UniPose_A_Unified_Multimodal_Framework_for_Human_Pose_Comprehension_Generation_CVPR_2025_paper.html>
- 代码：<https://github.com/VIPL-VISMOD/UniPose>

## 4.3 `ChatPose / PoseGPT`

定位：

- 多模态姿态理解与生成
- 强调通过聊天式交互完成姿态推理

优点：

- 与项目交互范式相容
- 更接近“用户对话 → 姿态构造”的体验

缺点：

- 公开代码形态不如前两者稳定
- 从公开仓库首页未直接看到明确 license，需要额外核验
- 工程不确定性较高

项目判断：

> 可以保留为研究支线，但不建议作为当前主依赖。

官方来源：

- 论文：<https://openaccess.thecvf.com/content/CVPR2024/papers/Feng_ChatPose_Chatting_about_3D_Human_Pose_CVPR_2024_paper.pdf>
- 代码：<https://github.com/yfeng95/PoseGPT>

## 4.4 `PoseScript / PoseFix`

定位：

- 更适合作为数据基础、benchmark 和姿态编辑研究参考

优点：

- 在文本—姿态对齐研究里基础性很强
- 对“文本修姿态”问题很有参考价值

缺点：

- 不适合作为当前产品的直接在线推理模块
- `PoseScript` 仓库公开信息显示使用 `CC BY-NC-SA 4.0`，商业落地要谨慎

项目判断：

> 适合作为评测和参考，不适合作为当前产品主模型。

官方来源：

- 仓库：<https://github.com/naver/posescript>
- PoseScript 论文：<https://arxiv.org/abs/2210.11795>
- PoseFix 论文：<https://arxiv.org/abs/2309.08480>

## 4.5 `CoT-Pose`

定位：

- 针对抽象提示词的姿态生成
- 更强调“推理链”能力

优点：

- 非常贴近普通用户不会精确描述关节的现实
- 与“让系统替用户吸收专业复杂度”的方向一致

缺点：

- 目前更像新近研究方向
- 现阶段不宜作为第一批生产依赖

项目判断：

> 应持续跟踪，但暂不作为第一代落地主模型。

官方来源：

- 论文：<https://arxiv.org/abs/2508.07540>

---

## 5. 推荐架构

当前最稳的架构不是“把工作流绑死到某个私有接口”，而是做成 provider 化分层，同时把第一主 provider 直接定为 `UniPose`：

### 5.1 `Seed Layer`

职责：

- 根据用户自然语言生成一个可用的单人物姿态初稿

推荐：

- 第一优先：`UniPose`
- fallback：`text-to-pose` 或 `heuristic`

输出：

- canonical `22-joint` 姿态
- seed metadata
- 置信度 / 匹配摘要

### 5.2 `Reasoner Layer`

职责：

- 理解模糊语义
- 理解参考图
- 对初稿姿态提出修正建议
- 在高层语义和结构化姿态之间做桥接

推荐：

- 第一优先：`UniPose`
- 研究备选：`ChatPose`

输出：

- refined pose proposal
- bone / limb level correction hints
- 约束性解释

### 5.3 `Canonical Pose Layer`

职责：

- 统一内部姿态表示
- 屏蔽各模型输出差异

系统内部必须统一成：

- root transform
- canonical `22-joint` positions
- local joint rotations
- IK targets
- source metadata

这一层已经在当前工程里有初步落地基础。

### 5.4 `Retarget + Constraint Layer`

职责：

- 将 seed / refined pose 映射到当前 rig
- 处理骨长差异
- 保证关节约束
- 生成 IK 微调目标

### 5.5 `Preview Layer`

职责：

- 驱动 skeleton 代理
- 驱动 `VRM`
- 输出 pose preview

---

## 6. 推荐部署模式

## 6.1 Local Lite

目标：

- 单机可用
- 最低工程风险
- 优先把 `UniPose-first` 工作流跑通

组成：

- `unipose` provider 接口
- `heuristic` fallback
- 当前 canonical pose pipeline
- 当前 `VRM` 预览

适用：

- 第一代可运行版本

## 6.2 Local Pro

目标：

- 在本地提供更强的语义理解和 refinement

组成：

- `UniPose` 负责 seed + refinement
- `text-to-pose` 作为可选 fallback

适用：

- 有较强 GPU 条件
- 希望减少人工纠偏

## 6.3 Research Mode

目标：

- 追踪前沿方法

组成：

- `UniPose`
- `ChatPose`
- `CoT-Pose`

适用：

- 对效果上限更敏感
- 能接受高维护成本

---

## 7. 对本项目的明确推荐

第一阶段推荐组合：

- `主 provider`：`UniPose`
- `统一内部表示`：当前 canonical `22-joint humanoid`
- `预览`：当前 skeleton + `VRM`
- `fallback`：`text-to-pose` 或 `heuristic`

也就是说：

> 当前应直接采用 `UniPose-first` 架构，但工作流层仍保持 provider 抽象，避免未来被单一模型实现绑死。

这是当前产品方向最一致、扩展性最好、也最符合单人物关键帧目标的路线。

---

## 8. 落地任务

下一步应按以下顺序实现：

1. 将当前启发式接口抽象为 `PoseProvider`
2. 增加 provider registry：
   - `unipose`
   - `heuristic`
   - `text_to_pose`
3. 为 `UniPose` 增加独立推理适配器
4. 增加模型输出到 canonical `22-joint` 的标准化映射
5. 为 `text-to-pose` 保留 fallback 接口
6. 在前端增加“生成多个姿态候选并切换”的能力

当前工程已经完成其中的前两步骨架：

- 已有 `PoseProvider` registry
- 已有 `UniPose-first` provider 路由
- 已有本地 runtime bridge：
  - 通过 `KEYFRAME_STUDIO_UNIPOSE_ROOT`
  - 通过独立 `UniPose` Python 环境
  - 通过子进程桥接官方 `inference.py`

因此后续工作的重点不再是架构切换，而是：

- 补更稳的 `UniPose` 常驻 worker
- 补参考图输入
- 补候选姿态排序与选择

---

## 9. 风险说明

### 9.1 关于本地部署

从官方公开实现看：

- `text-to-pose` 更适合作为先行本地部署方案
- `UniPose` 由于依赖更重的大模型组件，更适合在较强显存条件下使用

这里关于本地显存压力的判断，属于基于其公开依赖结构做出的工程推断，而不是仓库给出的硬性最低配置。

### 9.2 关于 license

- `text-to-pose`：官方仓库公开为 `MIT`
- `UniPose`：官方仓库公开为 `Apache-2.0`
- `PoseScript`：官方仓库公开为 `CC BY-NC-SA 4.0`
- `ChatPose / PoseGPT`：我在公开仓库首页未看到明确 license，当前应视为待核验

---

## 10. 结论

当前最合理的设计结论是：

- 用户不应直接承担专业微调过程
- 系统必须尽快接入真实 `TTP`
- 模型选型应优先考虑：
  - 开源
  - 本地部署
  - 单人物姿态种子质量
  - 与后续 `VLM` 协作层的兼容性

因此本项目建议采用：

> `UniPose` 作为第一代主姿态 provider，`text-to-pose` 作为轻量 fallback，而不是反过来。
