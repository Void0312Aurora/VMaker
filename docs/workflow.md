# workflow

## 1. 现状判断

> 补充说明：当前工作流已经进一步收缩到“单人物关键帧姿态工作台”，有关 `TTP / VLM` 的模型选型与部署设计见 `docs/TTP与VLM模型选型设计.md`。

当前项目已经完成了一轮最小工作流验证，但必须明确：

- 现在的前端更像“二维代理编辑壳层”，而不是“关键帧创作工作台”。
- 现在的所谓三维，仅仅是 `3D position + camera projection`，并不构成真正的三维场景结构。
- 当前火柴人与 box 资产只能用于验证交互链路，不能承担场景设计、构图判断、空间关系表达和后续可扩展任务。

因此，后续实现不能继续围绕当前 `Konva + stickman + box` 版本做表面增强，而需要切换为：

> 以真实 3D 场景结构为核心、以 3D 代理资产为编辑对象、以 2D 代理导出为接口层的关键帧设计系统。

---

## 2. 修正后的目标系统

新的系统应由四层组成：

### 2.1 Scene Graph Layer

这是系统的真实底座。

它负责描述：

- 场景节点
- 父子层级
- 3D 变换
- 资产引用
- 锚点与挂载关系
- 相机 rig
- 焦点对象
- 遮挡与层次语义

这里的对象不是“画出来的图元”，而是可编辑的三维节点。

### 2.2 3D Workspace Layer

这是用户真正工作的界面。

它负责：

- 三维场景浏览与相机控制
- 资产放置
- 平移/旋转/缩放
- 角色代理与姿态编辑
- 相机与构图编辑
- 焦点与可见性编辑

用户在这里面对的是“简化 3D 场景”，而不是二维投影草图。

### 2.3 Proxy Export Layer

这是从内部 3D 状态到外部 2D 表征的桥。

它负责输出：

- preview image
- pose map
- layout map
- depth map
- segmentation / id map
- camera metadata

注意：2D 图不是编辑源，而是导出层。

### 2.4 Copilot Layer

这一层由 `VLM` 驱动，但只输出结构化编辑建议。

它的输入是：

- 当前 3D 场景快照
- 当前 `SceneGraph / KeyframeSpec`
- 用户请求
- 可选参考图

它的输出是：

- `EditOperation`
- 构图建议
- 镜头建议
- 焦点和遮挡修正建议

---

## 3. 技术路线修正

### 3.1 前端

前端不应继续以 `Konva` 作为主舞台，而应改为：

- `React`
- `TypeScript`
- `Vite`
- `three.js`
- `react-three-fiber`
- `@react-three/drei`
- `zustand`

原因：

- 只有三维场景渲染与交互，才能承载真实空间编辑。
- 角色、家具、墙面、门窗、相机 gizmo 都应是 3D 对象。
- 2D overlay 可以保留，但只能作为辅助层。

### 3.2 后端

后端继续保留：

- `FastAPI`
- `Pydantic`
- `YAML/JSON`

后端负责：

- 结构化数据校验
- 场景与关键帧存储
- `EditOperation` 应用
- Proxy 导出
- Copilot 请求适配

### 3.3 资产格式

第一阶段建议统一采用：

- `glTF / GLB` 作为 3D 代理资产格式

理由：

- Web 原生支持好
- 前端加载成本低
- 可带层级结构
- 可逐步扩展材质、骨架、锚点、碰撞盒

### 3.4 角色代理策略

角色不应继续用纯火柴人，而应升级为：

- low-poly mannequin
- 简化骨架驱动的 humanoid proxy
- 支持少量姿态模板
- 支持 gaze / facing direction

第一阶段不追求真实人体，但必须具备“占位体积”和“姿态可读性”。

---

## 4. 需要新增的数据结构

当前 `SceneSpec / KeyframeSpec` 还不够，需要新增真实 3D 编辑所需的数据层。

### 4.1 `Transform3D`

```yaml
Transform3D:
  translation: [x, y, z]
  rotation_euler: [rx, ry, rz]
  scale: [sx, sy, sz]
```

### 4.2 `SceneNode`

```yaml
SceneNode:
  id: string
  type: actor | object | room | camera_rig | helper
  asset_ref: string | null
  parent_id: string | null
  transform: Transform3D
  visible: bool
  locked: bool
  tags: [string]
```

### 4.3 `AssetSpec`

```yaml
AssetSpec:
  id: string
  category: character | furniture | prop | architecture | helper
  source: string
  bbox: [x, y, z]
  anchors: [string]
  editable: bool
```

### 4.4 `PoseSpec`

```yaml
PoseSpec:
  id: string
  actor_id: string
  pose_name: string
  facing_direction: [x, y, z]
  gaze_target: string | null
```

### 4.5 `SceneGraph`

```yaml
SceneGraph:
  root_id: string
  nodes: [SceneNode]
  assets: [AssetSpec]
  active_camera_id: string
```

也就是说，后续的真实底座应从 `KeyframeSpec` 升级为：

> `ProjectBundle = CreativeIntent + SceneGraph + KeyframeSpec`

---

## 5. 前端工作台重构方案

### 5.1 `SceneViewport3D`

核心组件，替代当前 `CanvasPanel`。

负责：

- 3D 场景渲染
- 网格地面
- 轴辅助
- 相机轨道控制
- 节点选择
- 拖拽与 gizmo 操作
- 焦点对象高亮

### 5.2 `TransformGizmo`

负责：

- translate
- rotate
- scale
- snapping
- local / world 切换

第一阶段至少完成 translate。

### 5.3 `AssetBrowser`

负责：

- 展示角色代理
- 展示家具代理
- 展示建筑代理
- 支持拖入场景

### 5.4 `HierarchyPanel`

负责：

- 展示 `SceneGraph` 的节点树
- 节点选择
- 节点显隐
- 锁定状态
- 父子关系调整

### 5.5 `InspectorPanel`

负责：

- 位置、旋转、缩放
- 姿态模板
- 焦点对象
- importance / visibility
- camera rig 参数

### 5.6 `CameraComposer`

负责：

- 当前镜头类型
- 主体框选
- focal point
- 景别与视角
- look-at target
- frame-safe overlay

### 5.7 `ProxyPreviewPanel`

负责：

- 显示从 3D 场景导出的 2D 控制图
- preview / pose / depth / segmentation
- 用于快速检查导出效果

### 5.8 `CopilotPanel`

负责：

- 输入自然语言请求
- 展示建议列表
- 逐条 apply
- 显示修改 rationale

---

## 6. 资产系统实现策略

### 6.1 第一阶段不要追求“高质量美术资产”

但必须有“足够可信的 3D 代理资产”。

最小资产包建议为：

- 角色：mannequin standing / seated / leaning
- 家具：table / chair / bed / desk / sofa / shelf
- 建筑：floor / wall / door / window
- 小道具：letter / cup / book / lamp / box
- 辅助件：focus marker / gaze helper / camera helper

### 6.2 资产来源建议

第一阶段优先：

- 自制简化 low-poly 资产
- 开源可商用 low-poly 资产
- 统一单位、统一朝向、统一缩放规范

### 6.3 每个资产都要带元信息

不能只有模型文件，还要带：

- category
- bbox
- anchor points
- default scale
- placement hints
- editable fields

这样 Copilot 和布局系统才知道“桌子可以放信件，窗户可以提供朝向提示”。

---

## 7. 代理导出实现

前端或后端都可以做导出，但建议逻辑先由前端完成首版，后端负责复现与验证。

### 7.1 必需导出项

- `preview`
- `depth`
- `id mask`
- `layout`
- `pose`
- `camera metadata`

### 7.2 首版导出方式

用 3D 代理场景渲染不同通道：

- 普通 shaded 预览
- 纯色对象 id 通道
- 深度通道
- 线框或平涂 layout 通道
- 角色骨架叠加 pose 通道

### 7.3 为什么导出层重要

因为后续真正的图像/视频模型只应消费这一层，而不是直接消费工作台的原始编辑状态。

---

## 8. Copilot 的真实接入方式

Copilot 不能只看结构化 JSON，还必须看到“当前场景视图”。

因此请求格式应升级为：

```yaml
CopilotRequest:
  prompt: string
  keyframe_spec: object
  scene_graph_summary: object
  viewport_snapshot: image
  optional_references: [image]
```

返回仍然是：

```yaml
CopilotResponse:
  suggestions: [EditOperation]
```

也就是说，`VLM` 看到的是三维场景截图，而不是纯二维草图。

---

## 9. 实施阶段重新划分

### P2A：3D Workspace Core

目标：把当前二维画布升级成三维编辑器。

内容：

- 引入 `react-three-fiber`
- 场景网格、坐标轴、相机控制
- 3D 节点渲染
- 选择与基础拖拽

### P2B：Scene Graph + Asset System

目标：用 `SceneGraph` 替换当前扁平 actor/object 列表心智。

内容：

- 场景节点树
- 资产注册表
- GLB 资产加载
- 资产浏览器

### P2C：Transform + Inspector

目标：让用户真正编辑三维对象。

内容：

- transform gizmo
- inspector 数值编辑
- 节点层级与显隐
- camera rig 编辑

### P2D：Proxy Export

目标：从真实 3D 状态导出 2D 代理图。

内容：

- shaded preview
- id/depth/layout/pose 输出
- 预览面板联动

### P2E：Copilot Integration

目标：让 `VLM` 真正基于场景截图和结构状态给建议。

内容：

- snapshot capture
- prompt + scene graph summary
- suggestion preview
- apply-operation 闭环

### P2F：Project Persistence

目标：让工作台真正可用。

内容：

- 保存/加载项目
- 自动保存
- 导出 bundle
- 参考图管理

---

## 10. 立刻应该做的实现顺序

### Step 1

重构前端主画布：

- 删除“以 `Konva` 为主舞台”的设计
- 创建 `SceneViewport3D`
- 最先用 primitive geometry 占位

### Step 2

建立 `SceneGraph` 与 `SceneNode`：

- 当前 `actors / objects` 仍保留兼容层
- 但内部编辑逻辑改为节点树驱动

### Step 3

接入第一批 3D 代理资产：

- mannequin
- table
- chair
- wall
- window
- letter

### Step 4

实现三维选择与 transform：

- click select
- drag move
- inspector edit
- snap to ground

### Step 5

补 camera composer：

- active camera
- look-at target
- focal point
- shot framing helper

### Step 6

做 2D proxy export：

- 真实从 3D scene 渲染 preview/depth/layout

### Step 7

再重新接 Copilot：

- 让建议建立在真实三维场景之上

---

## 11. 不应该再做的事

以下方向当前不应继续投入：

- 继续美化二维火柴人
- 在 `Konva` 上叠加越来越复杂的假三维交互
- 用更多 box 规则去模拟真实资产
- 用 2D trick 代替真实 3D 场景结构

这些都会把系统拖入错误方向。

---

## 12. 当前推荐的下一实现任务

如果从现在开始继续编码，最优先任务应为：

1. 在 `apps/studio` 内引入 `react-three-fiber`
2. 新建 `SceneViewport3D` 取代现有主画布
3. 用 primitive mesh 先替代 stickman 与 box
4. 引入统一 `SceneNode / SceneGraph` 结构
5. 做基础选择、移动、相机 orbit 控制

也就是说：

> 下一步不是“继续补现有画布”，而是“正式开始 3D 工作台重构”。
