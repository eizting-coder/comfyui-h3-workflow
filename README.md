# ComfyUI H3 插件与工作流备份

从本机 ComfyUI 环境导出的插件源码与 H3 合并工作流，供备份和分享。基于 **ComfyUI 0.46.0**。

模型权重、图片、音视频、示例素材和历史备份均未打包。如需复现出片，请按本文末尾的依赖清单自行准备模型。

---

## 目录结构

```
.
├── custom_nodes/                       # 24 个插件 + 2 个单文件节点
│   ├── ComfyUI-H3-Latent-Relay/        # H3 无限接力
│   ├── ComfyUI_WB_H3Relay/             # 自研中继桥接
│   ├── ComfyUI_Lazybuxuexi/            # Lazy 系列节点
│   └── ...
├── workflows/
│   └── WB-合并工作流.json              # 主工作流（23 节点）
└── README.md
```

---

## 插件清单

按用途分组。所有插件均为源码，按各插件自带 README 安装依赖。

### H3 视频生成 / 接力

| 插件 | 说明 |
|---|---|
| `ComfyUI-H3-Latent-Relay` | H3 无限接力核心。上一段的 AV latent 按真实位置钉入本段，多段接成一条长片 |
| `ComfyUI-H3-Motion-Context` | 跨镜动作与声音延续，让 B 段接住 A 段末帧的运动速度 |
| `ComfyUI_WB_H3Relay` | 自研桥接节点：`WBH3RelayBridge`、`WBH3CutGate`、`WBH3ErcaiSwitch`、`WBH3SegFrames`、`WBH3AccelLora` |
| `ComfyUI-H3-IMG-Gen-SatoDive` | H3 图像生成，单节点单次采样，精确控制输出分辨率 |
| `Comfyui_Minimax_h3_latent_Upscaler` | H3 latent 空间放大 |
| `ComfyUI-YCNodes-MiniMax-H3` | 6 个 H3 专用节点：二采条件注入、时间分段提示词、感受野约束、动态 CFG、低噪精修、空间分块 |
| `h3-attention` | H3 推理注意力控制，减轻幻觉、身份漂移、参考丢失和提示词偏离 |
| `ComfyUI-Spark-H3` | Spark block-sparse 注意力，加速 H3 视频生成 |

### 提示词 / 分镜 / 编排

| 插件 | 说明 |
|---|---|
| `ComfyUI-Apt_Preset` | "Loader → Controller → Sampler" 框架，简化工作流连线 |
| `ComfyUI-MOSS-Storyboard` | 分镜、局部编辑与 LLM 提示词节点，含四格分镜板 |
| `ComfyUI_Lazybuxuexi` | Lazy 系列节点（`LazyH3Director`、`LazyH3Prompt`、`LazyH3LoraStack` 等） |
| `ComfyUI_Lazybuxuexi_zidingyi` | 自定义资源库：人物、场景、视频、道具、音频、krea2、merge、qwen、yue2 |

### 通用工具

| 插件 | 说明 |
|---|---|
| `ComfyUI-Easy-Use` | 常用工具与提示词节点集 |
| `ComfyUI-KJNodes` | 实用工具、模型优化与 QoL 节点 |
| `rgthree-comfy` | 工作流体验增强（Seed、Fast Bypass 等） |
| `ComfyUI-LegacyWidgetWidthFix` | LiteGraph 组件宽度 bug 的单节点 workaround |

### 视频后处理

| 插件 | 说明 |
|---|---|
| `comfyui-frame-interpolation` | 视频插帧（RIFE） |
| `comfyui-videohelpersuite` | 视频加载、合成、预览等 I/O 节点 |
| `flashvsr_ultra_fast` | 低显存 FlashVSR 超分 |
| `ComfyUI-VOSR2` | VOSR 2.0 一步超分（LightningDiT + Qwen-Image 2D VAE） |

### 音频 / 量化加载

| 插件 | 说明 |
|---|---|
| `ComfyUI-MMAudio` | MMAudio 音频生成节点 |
| `ComfyUI-GGUF` | GGUF 量化模型加载（含 Q8_CR、Ideogram 4、Krea 2） |

### 单文件节点

- `example_node.py.example` — ComfyUI 官方示例模板
- `websocket_image_save.py` — WebSocket 图像保存节点

---

## 工作流说明

`workflows/WB-合并工作流.json` 是主工作流，共 **23 个节点**，用于 H3 长片接力出片。

核心节点链路：

```
UNETLoader / CLIPLoader / VAELoader   →  模型加载
LazyH3Prompt / LazyH3Director         →  提示词与出片参数编排
WBH3RelayBridge / WBH3CutGate / WBH3ErcaiSwitch  →  段间桥接与切镜控制
H3RelayChain / H3RelayLatentSave / H3RelayLatentLoad / H3RelayAudioSeam  →  接力状态传递
MiniMaxH3ReferenceToVideo             →  实际出片
CreateVideo / SaveVideo               →  合成与落盘
```

该工作流引用了外部模型路径（见下），导入后需在加载器节点中重新选择本机实际存在的模型。

---

## 依赖模型（不在仓库内）

工作流引用的权重文件，需自行下载并放到 ComfyUI 对应目录：

| 类型 | 文件 |
|---|---|
| VAE | `minimax_h3_video_vae_int8_convrot.safetensors` |
| 音频 VAE | `minimax_h3_audio_vae_fp32.safetensors` |
| 文本编码器 | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| 主模型 | `Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_int8_convrot.safetensors` |
| 主模型 | `minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors` |
| LoRA | `Motion_Repair_V2.safetensors` |
| LoRA | `H3_COMBAT_V3.safetensors` |
| LoRA | `H3/NSFW/` 目录下两个 LoRA（工作流中仅保存路径引用，权重未包含） |

> 注：部分 LoRA 路径指向 `H3/NSFW/` 目录。仓库里只有路径字符串，没有任何权重文件。

---

## 安装

1. 安装 ComfyUI 0.46.0 或兼容版本。
2. 把 `custom_nodes/` 下的插件目录复制到你的 ComfyUI `custom_nodes/`。
3. 按各插件 README 安装 Python 依赖（部分插件有 `requirements.txt`）。
4. 把 `workflows/WB-合并工作流.json` 放进 ComfyUI 的 `user/default/workflows/`。
5. 下载上表模型，重启 ComfyUI，在加载器节点里选中对应模型即可。

---

## 说明

- 本仓库仅含代码与配置，不含任何模型权重、生成图片或视频。
- 备份时已剔除 `back/`、`backup/`、`examples/`、`docs/`、`ckpts/` 等目录，以及所有二进制素材。
- 插件按原样导出，未做功能修改；自研部分集中在 `ComfyUI_WB_H3Relay` 和 `ComfyUI_Lazybuxuexi_zidingyi`。
