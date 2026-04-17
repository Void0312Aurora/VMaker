# 关键帧规范与 VLM 协作设计

## 1. 目标

本文件用于把前两份文档中的原则落到可实现层面，重点回答四个问题：

- 单关键帧到底保存哪些信息。
- 用户通过什么界面编辑这些信息。
- `VLM` 在系统中具体输出什么。
- 第一版最小可用系统该如何切分模块。

## 2. 关键设计判断

### 2.1 不做自动场景生成器

第一版不尝试：

- 仅通过文本自动完成场景设计。
- 仅通过 `LLM` 推出可靠构图与空间关系。
- 直接输出高保真最终图像。

第一版必须承认：

- 用户要参与设计。
- 系统负责降低复杂度。
- `VLM` 负责把模糊请求转成局部可执行编辑。

### 2.2 关键帧不是图片，而是规范

关键帧应视为一个结构对象，而非单张图像。图像只是它的可视代理。

因此，系统中的主数据结构应为 `KeyframeSpec`。

## 3. 数据结构

### 3.1 `CreativeIntent`

```yaml
CreativeIntent:
  narrative_goal: string
  emotional_tone: string
  style_keywords: [string]
  references:
    - id: string
      type: image | sketch | text_note
      uri: string
  user_notes: [string]
```

说明：

- 表达用户“想要什么”。
- 不要求结构严密。
- 允许模糊和不完整。

### 3.2 `SceneSpec`

```yaml
SceneSpec:
  id: string
  template: string
  environment:
    location_type: indoor | outdoor
    time_of_day: day | dusk | night
    weather: string
  actors:
    - id: string
      role: string
      proxy_type: stickman | mannequin | custom
  objects:
    - id: string
      category: string
      proxy_type: box | plane | icon | custom
  static_layout:
    floor: true
    walls: [string]
    anchors: [string]
```

说明：

- 描述“场景里有什么”。
- 还不描述某一时刻的冻结状态。

### 3.3 `KeyframeSpec`

```yaml
KeyframeSpec:
  id: string
  scene_id: string
  intent_ref: string
  shot:
    shot_type: wide | medium | closeup | over_shoulder
    camera_angle: eye_level | low_angle | high_angle | dutch
    focus_subject: string
    framing_notes: [string]
  camera:
    position_3d: [number, number, number]
    look_at_3d: [number, number, number]
    focal_length: number
  actors:
    - actor_id: string
      position_3d: [number, number, number]
      rotation_3d: [number, number, number]
      pose_id: string
      gaze_target: string
      screen_anchor: left | center | right
      visibility: must_visible | partial_ok
  objects:
    - object_id: string
      position_3d: [number, number, number]
      rotation_3d: [number, number, number]
      scale_3d: [number, number, number]
      state: string
      importance: primary | secondary | background
  composition:
    focal_point_2d: [number, number]
    depth_layers:
      foreground: [string]
      middleground: [string]
      background: [string]
    occlusion_priority:
      - front: string
        back: string
  lighting:
    preset: string
    key_light_direction: string
    contrast: low | medium | high
  constraints:
    - id: string
      type: visibility | spatial | narrative | composition
      rule: string
      severity: soft | hard
  proxy_outputs:
    pose_map: string
    layout_map: string
    depth_map: string
    preview_image: string
```

说明：

- `SceneSpec` 管“世界里有什么”。
- `KeyframeSpec` 管“这一时刻世界是什么样子”。

### 3.4 `EditOperation`

```yaml
EditOperation:
  id: string
  source: user | vlm | system
  op_type: string
  target_id: string
  params: object
  rationale: string
  preview_only: boolean
```

推荐的 `op_type`：

- `add_actor`
- `remove_actor`
- `move_actor`
- `set_pose`
- `set_gaze_target`
- `add_object`
- `move_object`
- `resize_object`
- `set_camera_shot`
- `set_camera_angle`
- `set_focus_subject`
- `set_lighting_preset`
- `add_constraint`
- `remove_constraint`

### 3.5 `ValidationReport`

```yaml
ValidationReport:
  score: number
  issues:
    - id: string
      type: occlusion | focus | layout | constraint_conflict | exportability
      level: info | warning | error
      message: string
      suggested_fix: string
```

## 4. 用户界面组件

### 4.1 Asset Panel

负责：

- 添加角色代理。
- 添加道具代理。
- 选择场景模板。
- 载入参考图。

### 4.2 Canvas

这是主要工作区，负责：

- 显示关键帧代理图。
- 拖拽角色和物体。
- 调整画面层次。
- 查看焦点、视线和遮挡关系。

### 4.3 Inspector

负责编辑被选中对象的结构化属性：

- 位置与朝向。
- 姿态模板。
- 重要性级别。
- 是否必须可见。
- 当前绑定约束。

### 4.4 Copilot Panel

负责接收用户自然语言请求，并展示 `VLM` 给出的建议列表。

用户应能：

- 查看修改理由。
- 预览修改前后差异。
- 接受单条建议。
- 接受一组建议。
- 拒绝建议并继续手动编辑。

### 4.5 Validation Panel

负责实时报告问题与系统建议，例如：

- 主体不够突出。
- 焦点被前景遮挡。
- 相机过远导致情绪表达不足。
- 当前关键帧缺少可导出深度层次。

## 5. `VLM` 协作边界

### 5.1 `VLM` 该做什么

- 理解用户的模糊语言请求。
- 联合理解当前代理画面与参考图。
- 输出一组局部编辑操作。
- 在必要时提示约束冲突。
- 给出简短解释，而不是黑盒结论。

### 5.2 `VLM` 不该做什么

- 未经确认时直接重写整个场景。
- 跳过结构层，直接只改最终图。
- 忽略已有约束与用户明确指定的焦点。
- 产生不可回退、不可追踪的修改。

### 5.3 理想交互示例

用户请求：

> 让主角离窗更近一点，镜头压低一些，但不要挡住桌上的信。

`VLM` 输出：

```yaml
- op_type: move_actor
  target_id: actor_main
  params:
    delta_3d: [0.6, 0.0, -0.2]
  rationale: 主角靠近窗边以增强空间张力

- op_type: set_camera_angle
  target_id: camera_main
  params:
    camera_angle: low_angle
  rationale: 低机位可增强压迫感

- op_type: add_constraint
  target_id: letter_01
  params:
    rule: letter_01 must remain visible
    severity: hard
  rationale: 避免主体移动后遮挡关键信息
```

用户可以逐条接受，也可以先预览再决定。

## 6. 代理视图的视觉语法

为了让用户和 `VLM` 都能稳定理解关键帧，代理视图应尽量固定视觉语法。

建议如下：

- 角色：使用统一比例的人形代理或火柴人骨架。
- 道具：使用清晰的 box 或图标代理。
- 焦点：使用高亮框或中心标记。
- 视线：使用箭头或锥形提示。
- 深度层：使用分层阴影或边框粗细提示。
- 遮挡：使用半透明前景与显式层级关系标记。

视觉语法越稳定，用户越容易理解，`VLM` 的视觉 grounding 也越可靠。

## 7. MVP 模块切分

建议第一版只实现以下模块：

- `scene_workspace`
  - 新建场景、加载模板、保存状态。
- `asset_toolkit`
  - 角色代理、道具代理、基础姿态模板。
- `keyframe_store`
  - 保存与加载 `SceneSpec`、`KeyframeSpec`。
- `proxy_renderer`
  - 生成预览图、布局图、姿态图、深度图。
- `vlm_copilot`
  - 接收用户请求，输出 `EditOperation` 列表。
- `validator`
  - 生成 `ValidationReport`。
- `render_bridge`
  - 导出后续模型可消费的数据包。

## 8. MVP 范围建议

为了快速跑通闭环，建议限制为：

- 单场景。
- 单关键帧。
- 室内模板优先。
- 1 到 2 个角色。
- 基础道具，如桌椅、门窗、信件。
- 基础镜头，如远景、中景、近景、过肩。
- 基础风格参数，如白天、夜晚、冷暖色调。

该范围已经足够验证：

- 数据结构是否合理。
- 用户交互是否顺手。
- `VLM` 协作是否真正降低了复杂度。
- 导出结果是否能支撑后续渲染。

## 9. 下一步工程建议

如果进入实现阶段，建议优先顺序如下：

1. 先定义数据结构并固定 JSON 存储格式。
2. 再实现最基础的二维关键帧画布。
3. 然后接入对象属性编辑与约束面板。
4. 再接 `VLM` 协作面板，只输出建议不自动执行。
5. 最后补上代理图导出与渲染桥接。

## 10. 结论

单关键帧系统的价值，不在于立刻生成高质量视频，而在于为整个项目建立一个稳定的“创作与控制接口”。

只要以下四件事成立，项目就拥有了坚实起点：

- 用户能直接设计关键帧。
- 系统能把关键帧保存为结构化规范。
- `VLM` 能把自然语言转为局部编辑建议。
- 关键帧能稳定导出为后续渲染条件。

在这个基础上，再扩展到动作、多关键帧、导演层与完整视频生成，才是健康的工程路径。
