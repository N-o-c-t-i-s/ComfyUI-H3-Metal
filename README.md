# ComfyUI-H3-Metal

在 Apple Silicon 上用 MiniMax H3 做动作迁移。把参考图和动作视频接入 ComfyUI，原生 Metal 引擎负责生成画面与声音。支持独立调节多枚 LoRA、Turbo、双采放大、人脸局部细化和断点续跑。

Native Metal inference for MiniMax H3 Singularity V3 Ref2VA pruned INT8 on Apple Silicon. Includes a standalone CLI and two ComfyUI motion transfer workflows.

## M5 Pro 实测

**1344×768、243 帧、10.125 秒的双参考图视频，完整生成从 77 分 38 秒降到 43 分 14 秒。** 测试机是 M5 Pro，16 核 GPU，48 GB 统一内存。两次都使用 [Singularity V3 示例 01](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3/tree/6a071b1cab44c5ace5b611644673683005d42653/assets/cases/01) 的两张参考图、同一提示词、种子 42 和 8 步 Turbo。

| 单采路径 | 完整耗时 | 平均每步去噪 | H3 进程峰值 | 系统 Swap 峰值增量 |
|---|---:|---:|---:|---:|
| 早期 INT8 适配版 · MPS | 77 分 38 秒 | 542.82 秒 | 34.73 GiB | 4.17 GiB |
| 优化版 · NAX `preview4` | **43 分 14 秒** | **284.24 秒** | **29.62 GiB** | **0.00 GiB** |

端到端提速 **1.80 倍**，节省 **44.3%** 时间。上表来自合并插件前各一次完整实跑。优化版同时改进了注意力和内存复用。`preview4` 对远距离视频位置采用近似注意力，同种子下也可能改变细节和动作。

**ComfyUI 动作迁移**另测了 608×352、56 帧、8 步的基础工作流。旧版用时 4 分 05 秒，新版用时 **2 分 36 秒**。其中动作编码从 112.40 秒缩短到 14.88 秒。高清均衡版同样取 56 帧，从 896×512 放大至 1344×768，8 + 2 步共 **9 分 31 秒**。详见[测试方法、逐步耗时和高清工作流数据](benchmarks/README.md)。

## 选一个工作流

| 工作流 | 参数 | 用途 |
|---|---|---|
| [01 基础动作迁移](workflows/01-motion-transfer.json) | 608×352，56 帧，8 步 Turbo | 先检查角色、动作节奏和提示词 |
| [02 高清动作迁移](workflows/02-motion-transfer-hq.json) | 896×512 → 1344×768，175 帧，默认均衡 | 保留首轮，在潜空间放大 1.5 倍后补采 |

两份都使用同一份引擎和权重。插件默认显示 7 个节点，另保留 3 个旧节点 ID 供已有工作流加载。插件只处理接入 H3 节点的任务，其他 ComfyUI 工作流可以继续使用原来的采样器。

## 安装

实测环境为 macOS 27.2.1、Metal 4、ComfyUI 0.48.2、前端 1.61.16 和 Python 3.13。建议用 M5 系列测试 TensorOps 路径。其他芯片和内存容量尚未实测。准备好 Xcode 命令行工具、Swift、FFmpeg（含 `ffprobe`）、Python 3.11 或更高版本和能使用原生视频节点的 ComfyUI。

在 **ComfyUI 根目录**打开终端，激活其 Python 环境后运行以下命令。若旧版 H3 插件已经注册了同名节点，请先把旧插件入口移出 `custom_nodes`，原项目和权重可以保留。

```bash
git clone https://github.com/N-o-c-t-i-s/ComfyUI-H3-Metal.git custom_nodes/ComfyUI-H3-Metal
cd custom_nodes/ComfyUI-H3-Metal
make -j4
python3 -c "import av, numpy, PIL, safetensors, torch, cv2"
```

ComfyUI 提供大部分 Python 依赖。若缺少 `cv2`，在同一环境运行 `python3 -m pip install opencv-python`。已安装可用的 OpenCV 时可直接使用。编译生成一个 `engine/h3`、潜变量读写库和用于人脸定位的 Swift 工具。

### 准备模型

唯一的 DiT 是 [Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)，大小 **20.97 GB**。完整运行还需要 Qwen3-VL INT8、音视频 VAE 和分词器。下表按十进制 GB 计算，磁盘还需为输出和缓存留空间。

| 配置 | 包含内容 | 总量 |
|---|---|---:|
| `core` | 推理主模型、编码器、VAE、分词器与配置 | 59.14 GB |
| `basic` | core、动作迁移 LoRA、8 步 Turbo | 61.28 GB |
| `hq` | basic 和 LBH 放大模型，支持两份工作流 | 61.64 GB |
| `all` | hq、4 步 Turbo 和一枚可选风格 LoRA | 63.86 GB |

先用 `python3 scripts/models.py --check` 离线检查。缺少文件时会列出清单并返回非零状态。若已有相同目录结构，下面的命令可按文件建立本地链接。第一个路径指向含 `Ref2VA/` 和 `loras/` 的目录，第二个路径指向放大权重文件。只用基础版时可改为 `--profile basic` 并省略 `--upscaler`。

```bash
python3 scripts/models.py --profile hq --link-from "/path/to/models" \
  --upscaler "/path/to/minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
```

需要补齐文件时再执行下载。脚本只从[固定版本清单](model-sources.json)选择文件，跳过大小匹配的现有文件，支持续传并校验新下载的 SHA-256。遇到已有文件不匹配会停止并保留它。

```bash
python3 scripts/models.py --profile hq --download
python3 scripts/models.py --profile hq --verify
```

权重保存在 `engine/models/Ref2VA/`、`engine/models/loras/` 和 `upscaler/`。脚本会在插件的模型目录中创建 `FL2VA → Ref2VA` 兼容链接，两者共用同一份文件。仓库不含权重、编译产物或人物素材。

## 开始生成

1. 重启 ComfyUI 并刷新网页。双击 [Start-Comfy.command](Start-Comfy.command) 打开工作流目录。安装了 Comfy Desktop 时它也会启动应用。
2. 将 `01` 或 `02` 的 JSON 拖入画布，分别替换 `reference.png` 和 `motion.mp4`。动作视频从片头按 24 fps 取帧。56 帧需至少 2.34 秒，175 帧建议准备 7.3 秒以上。
3. 在首轮节点修改提示词、种子、步数和尺寸后排队。宽高均为 32 的倍数，总面积上限为 1344×768。帧数从 22 开始每次增加 17，最多 362 帧。结果由原生 Save Video 节点写入 ComfyUI 的 `output/video/`。

**高清档位**　右键 `02` 的「H3 Metal · 可续跑首轮」选择「均衡」或「高质量」。切换保留提示词、种子、LoRA 权重、尺寸、时长及整帧补采参数。

| 设置 | 均衡（默认） | 高质量 |
|---|---|---|
| 首轮 | 8 步 Turbo，`preview4` | 20 步，关闭 Turbo，`dense` |
| 整帧补采 | LBH 档位 2，2 步，起始噪声 0.55 | 相同 |
| 人脸补采 | 关闭 | 局部放大 3 倍，2 步，融合 0.55 |
| 保存 | 首轮、成片 | 首轮、整帧中间结果、成片 |

建议先跑均衡。面部细节不足时，再用高质量档。人脸跟踪不可靠时会保留整帧结果。要少改动原画面，可以试试 LBH 档位 1、3 步和起始噪声 0.38。「保留首轮区域」的默认强度为 0。

**LoRA 和声音**　Turbo 开启时，首轮选择 4 或 8 步，插件自动选用对应权重。附加 LoRA 放入 `engine/models/loras/`，刷新后串联「H3 Metal · LoRA」并接到生成节点的 `loras` 输入。每枚可单独调节强度。动作迁移和 Turbo 使用各自的参数，无需重复挂载。`generate` 联合生成音视频，`guide` 使用引导音频，`keep_original` 保留引导片的原声。后两种需要输入视频含有音轨。

**续跑和缓存**　高清版默认 `reuse_or_generate`。中断后保持素材和首轮参数相同再排队，可以从已保存的完整步骤继续。仅修改补采设置时可复用首轮。插件目录中的 `in-progress/`、`saved-first/` 与 `saved-layers/` 分别存放未完成的采样进度、首轮和后续结果。它们可能包含私人素材，已从 Git 排除。清空相应目录会失去对应的续跑或复用能力。

## 命令行与验证

独立配置见 [engine/model.json](engine/model.json)。命令行相对路径以 `engine/` 为基准。下面的命令会先预览参数，移除 `--dry-run` 后才开始生成。可重复添加 `--reference` 和 `--lora 文件 权重`。

```bash
python3 engine/run.py --dry-run --reference "/path/to/reference.png" \
  --prompt "A small orange ball bounces twice. Soft taps in a quiet room." \
  --width 768 --height 448 --frames 56 --seed 42 --turbo 8 --attention preview4 \
  --output renders/example.mp4
```

在插件目录运行 `make test` 检查原生实现，缺少外部测试数据的用例会标记为跳过。运行 `make test-python PYTHON="$(command -v python3)"` 检查插件和工作流。插件位于其他目录时把环境变量 `COMFYUI_ROOT` 指向含 `main.py` 的目录。

## 来源

引擎基于 [mics8128/h3-lora](https://github.com/mics8128/h3-lora/tree/645a0444da8b84c3f2e3c0dc22c9cb2883139b43)、[zuiho-kai/h3-metal](https://github.com/zuiho-kai/h3-metal) 和 [antirez/h3.c](https://github.com/antirez/h3.c)。本项目集成了剪枝 INT8 加载、M5 注意力和动作编码优化、潜变量双采、断点续跑和 ComfyUI 节点。

模型与适配器来自 [DataifyResearch](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)、[MiniMaxAI](https://huggingface.co/MiniMaxAI/MiniMax-H3)、[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3)、[lightx2v](https://huggingface.co/lightx2v/Minimax-h3-Turbo)、[Alissonerdx](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI)、[LBH-123-AI](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 和 [lovis93](https://huggingface.co/lovis93/studio-1939-old-animation-lora-minimax-h3)。

代码与第三方说明见 [LICENSE](LICENSE)、[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [LBH 许可](upscaler/LICENSE-LBH.txt)。各权重依其发布方条款使用。
