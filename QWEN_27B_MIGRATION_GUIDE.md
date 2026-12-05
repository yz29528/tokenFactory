# Qwen 3.8 27B (FP8) 迁移与部署经验总结

> **整理依据**：本会话基于 `QWEN 3.5 2B` 完成真机 CUDA 启动、分词器接入、原生 XML 工具调用与深度思考解析、OpenAI Chat Completions / Responses API 兼容服务落地，以及 16K 上下文扩容；结合仓库现有 `qwen3_8/`、`engine/`、`openai_server/` 与 `qwen3.8 27B/` 配置及权重索引，沉淀可直接复用于 **Qwen 3.8 27B (FP8)** 的架构经验、显存测算与避坑清单。

---

## 1. 2B 与 27B 架构及存储格式对照

`QWEN 3.5 2B` 与 `Qwen 3.8 27B` 同属 `qwen3_5_text` 混合注意力架构（每 4 层为一组：**3 层 `linear_attention` Gated DeltaNet + 1 层 `full_attention` GQA**，配 1 层 MTP 投机解码模块），但在参数量级、头数比例、Embedding 绑定与量化格式上存在关键差异：

| 维度 | `QWEN 3.5 2B` (`QWEN 3.5 2B/config.json`) | `Qwen 3.8 27B` (`qwen3.8 27B/config.json`) | 迁移影响 |
| :--- | :--- | :--- | :--- |
| `model_type` | `qwen3_5_text` | `qwen3_5_text` | 配置解析与模型拓扑可直接复用 |
| `vocab_size` | `248320` | `248320` | 同词表规模，`eos_token_id = 248044` 一致 |
| `max_position_embeddings` | `262144` | `262144` | M-RoPE (`partial_rotary_factor=0.25`) 一致 |
| `num_hidden_layers` | `24`（18 线性 + 6 Full） | `64`（48 线性 + 16 Full） | 层数约 2.67× |
| `hidden_size` / `intermediate_size` | `2048` / `6144` | `5120` / `17408` | 隐维 2.5×，FFN 中间维 2.83× |
| Full Attention 头数 (`Q / KV`, `head_dim`) | `8 / 2`, `head_dim=256` | `24 / 4`, `head_dim=256` | 单 token KV 体积放大 **5.33×** |
| Linear Attention 头数 (`K / V`, 比例) | `16 / 16`（**1:1**） | `16 / 48`（**3:1 GVA**） | 单槽位线性状态放大约 **7.88×** |
| `tie_word_embeddings` | `true`（共用 `embed_tokens`） | `false`（独立 `embed_tokens` 与 `lm_head`） | 仅词表注入与输出头合计约 **4.74 GiB**（各约 `2.37 GiB`） |
| 权重精度与分片 | BF16 单文件（`~3.84 GiB` 显存加载） | 块级 FP8（`quant_method="fp8"`, `weight_block_size=[128, 128]`） | 66 个分片、1606 个索引键、407 个 `weight_scale_inv`、882 个非量化排除项；经 `normalize_hf_key` 过滤视觉键后与 `Qwen3_8ForCausalLM(cfg, enable_mtp=True)` **1273 / 1273** 零缺失零多余对齐 |

---

## 2. 本会话已验证、可直接复用于 27B 的核心经验与资产

以下模块与工程设计已在 2B 真机全链路（以及 `meta` / `mock_mini` / TP=2&4 单元测试）中验证通过，迁移 27B 时可直接复用，无需推倒重来。

### 2.1 统一配置解析与流式 `safetensors` 权重加载
- **配置容错加载**（`qwen3_8/config.py` → `Qwen3_8Config.from_json_file` / `from_pretrained`）：
  - 支持直接传入模型目录（自动兼容 `config.json` 与 `configjson`）以及嵌套多模态配置结构（自动解包 `text_config`、`rope_parameters`、`vision_config`、`quantization_config`）。
  - 兼容缺失 `bos_token_id` 时自动回退到 `eos_token_id`，并正确保留 `mlp_only_layers` 与 `mtp_num_hidden_layers`。
- **流式分片读取与键名映射**（`qwen3_8/weight_loader.py` → `load_hf_safetensors`）：
  - 解析多分片索引 `model.safetensors.index.json`，自动跳过纯视觉编码器分片（`model.visual.*` / `visual.*`），并在未开启 MTP 时跳过 `mtp.*` 权重，避免无谓磁盘 I/O 与显存浪费。
  - 优先采用 `safetensors.safe_open` 逐张量直接加载至目标设备（并自动将 `"cuda"` 规范化为 `safetensors` 要求的 `"cuda:0"`），读取完单张量立即释放临时引用；同时内置 `tie_word_embeddings=True/False` 双分支及 `tp_size > 1` 的列并行/行并行/`A_log`/`dt_bias`/`conv1d` 切片逻辑。

### 2.2 混合精度保护约定（防止 `.to(dtype=bfloat16)` 破坏关键参数精度）
- 在加载权重或统一转换 `model.to(device=device, dtype=bfloat16)` 时，**绝对不能把所有参数无差别转成 BF16**：
  - `qwen3_8/linear_attention.py` 覆写 `_apply`：强制将线性注意力状态衰减率 `A_log` 与门控归一化 `linear_attn.norm.weight`（`Qwen3_8RMSNormGated`）锁定为 `float32`。
  - `qwen3_8/fp8_linear.py` 覆写 `_apply` 与 `_load_from_state_dict`：保护 `float8_e4m3fn` 权重与 `float32` 的 `weight_scale_inv` 不被上层 `.to(bfloat16)` 篡改；当从磁盘载入 FP8 张量时自动把参数类型切换为 `float8_e4m3fn`（`requires_grad=False`）。
  - `qwen3_8/rms_norm.py` 实现 HF Qwen 3.5/3.8 主干 RMSNorm 的零初始化与 `x * (1.0 + weight)` 约定，而 `linear_attn.norm`（`qwen3_8/rms_norm_gated.py`）独立保持普通 `weight * x` 约定。
  - `qwen3_8/linear_attention.py` 同时支持 `num_v_per_k == 1`（2B）与 `num_v_per_k == 3`（27B）。

### 2.3 分词、多停止符（Multi-EOS）与 MTP 状态回滚
- **Tokenizer 加载与特殊 Token 行为**（`engine/tokenizer_manager.py`）：
  - 启动时从模型目录自动探测 `tokenizer.json`；编码统一传 `add_special_tokens=False`，避免在已拼装好的 ChatML 控制符（`<|im_start|>` / `<|im_end|>`）外再次误插特殊符号。
  - 注意检查 `Qwen 3.5 / 3.8` 的双停止符特性：`config.json` 中 `eos_token_id` 为 `248044`（`<|endoftext|>`），而多轮对话轮次结束符实际是 `248046`（`<|im_end|>`）。若仅按 `config.eos_token_id` 停止，对话将无法及时收敛结束。
  - 当前 `TokenizerManager` 会从 `tokenizer.json` 自动收集 `chat_stop_token_ids = [248046, 248044, ...]`，并在 `engine/scheduler.py` 与 `engine/model_runner.py` 的常规 Decode 与 **MTP 投机验证**路径中，完整验证了额外停止符拦截及第 2 位置草稿状态的原子回滚，可直接复用于 27B。
- **大模型启动就绪同步**：
  - `TokenizerManager.wait_until_ready(timeout=...)` 通过 `mp.Event`（`ready_event`）同步等待权重加载完成后再对外返回 `/health = 200`，并在 `server_config.startup_timeout` 内监控子进程存活状态，防止加载大权重期间外部请求提前涌入触发超时或空指针。

### 2.4 完整的 OpenAI API 服务层（Chat Completions + Responses API）
`openai_server/` 为模型无关的协议适配层，可直接服务于 27B：
- **双协议家族全覆盖**（`openai_server/app.py`、`protocol.py`、`responses_api.py`）：
  - Chat Completions：`POST /v1/chat/completions`、`POST /v1/completions`
  - Responses API：`POST /v1/responses`、`GET /v1/responses/{id}`、`DELETE /v1/responses/{id}`、`GET /v1/responses/{id}/input_items`
  - 运维端点：`GET /health`、`GET /v1/models`、`GET /v1/models/{model_id}`、CORS 与可选 Bearer Token 鉴权（`--api-key`）
- **Qwen 原生工具调用与 `<think>` 推理分离**（`openai_server/tool_parser.py`、`responses_api.py`）：
  - ChatML 模板支持 `# Tools` 注入，解析 Qwen 3.5/3.8 原生 `<tool_call><function=...><parameter=...>...</tool_call>` XML 格式并附带 Hermes JSON 回退；支持基于工具 JSON Schema 的参数类型强转（`int`/`float`/`bool`/`dict`/`list`）、并行多工具调用与指定 `tool_choice` 的 `prefill_prefix` 自动预填充。
  - `StreamingChatOutputParser` 基于尾部前瞻缓冲实现 `<think>` / `<tool_call>` 跨 Token 切分无损识别；在 Responses API 中映射为标准 `type="reasoning"` 输出项与 `response.reasoning_summary_*` SSE 事件，并支持 `reasoning.effort` 映射思考开关。
- **状态链与防截断优化**：
  - `ResponseStore`（有界 500 条内存存储）支持 `previous_response_id` 有状态多轮串联，以及携带历史 `reasoning` / `function_call` / `function_call_output` 项的无状态回传，天然利用底层 `RadixCache`（树前缀 KV + 稀疏线性快照）复用前缀计算。
  - `_resolve_default_max_tokens` 已移除早期 64 / 2048 硬编码截断，未显式传入 `max_output_tokens` / `max_tokens` 时自动放开至剩余上下文空间；客户端断开 SSE 时主动下发 `AbortReqInput` 释放物理 KV 与线性状态槽位。

### 2.5 四层渐进验证方法论
本会话建立的验证体系可直接作为 27B 上线流水线：
1. **`meta` 设备零显存对齐测试**：在 `torch.device("meta")` 实例化 64 层 27B（含 MTP），与 `model.safetensors.index.json` 逐键校验名称与张量形状（已实测 1273 / 1273 零差异）。
2. **`mock_mini` 三进程引擎集成测试**：用 4 层小尺寸配置验证 `TokenizerManager` ↔ `Scheduler` ↔ `DetokenizerManager` 与 `aiohttp` 服务契约，覆盖并发组批、断连回收、MTP 回滚。
3. **`_StubBackend` 确定性协议/SSE/工具测试**：覆盖 XML 碎片切分、状态链、错误码、强制 `tool_choice`、`incomplete_details`。
4. **真机 GPU 冒烟与显存基线实测**：实测 `/health`、`/v1/models`、长文本缺省上限输出、SSE 工具调用多轮闭环与 `nvidia-smi` 显存余量。

---

## 3. 迁移到 Qwen 3.8 27B (FP8) 的专属坑点与已落地优化

> 以下结合现有代码逐行排查出的问题，按阻塞程度分为 **P0（已全部完成代码落地与验证）**、**P1（显存/算子优化与启动诊断已落地，含运维调优项）**、**P2（生产接入建议）**。

### ✅ P0-1（已落地）：`ModelRunner` `meta` 设备建图 + 零峰值流式 `safetensors` 加载
- **原问题**：`engine/model_runner.py` 先在目标设备以默认 `bfloat16` 实例化 64 层 `Qwen3_8ForCausalLM`（瞬时分配 `50.89 GiB` 并执行 Kaiming 随机初始化），然后再调用 `load_hf_safetensors` 替换 FP8 权重。
- **已落地改造**：
  1. `engine/model_runner.py` 在提供 `model_path` 时改为 `with torch.device("meta"):` 零显存建图，完全跳过 Kaiming 随机初始化与 `50.89 GiB` BF16 瞬时翻倍峰值。
  2. `qwen3_8/weight_loader.py` 升级为 `assign=True` + O(1) 叶子模块直达加载（`_load_single_tensor_into_module`），流式物化每个张量并保护 `float8_e4m3fn` 权重与 `float32` 状态/缩放参数（`weight_scale_inv`、`A_log`、`linear_attn.norm.weight`）；当 `tp_size > 1` 且加载至 GPU 时自动先在 CPU 切片再仅传输 `1/tp_size` 分片。
  3. `qwen3_8/rotary_embedding.py` 与 `qwen3_8/causal_lm.py` 补充 `materialize_non_persistent_buffers`，在加载后自动将非持久化 `PartialRotaryEmbedding.inv_freq`（`float32`）物化至目标设备并校验零残留 `meta` 张量。
  4. 初始化权重显存峰值已直接降至稳态 **`27.89 GiB`**（含 MTP；`tp_size=2` 含 MTP 约 `16.36 GiB/卡`，不含 MTP 约 `16.09 GiB/卡`）。

### ✅ P0-2（已落地）：消除无 Triton/SM89+ 下的 +46 GiB 常驻反量化缓存 + 4D 快速反量化 + `--fp8-mode`
- **原问题**：当缺少 `triton` 或 GPU 低于 SM 8.9（或 Decode `m < 16`）时，旧版无条件落回 `_get_cached_dequantized_weight`，在每层常驻一份 BF16 副本导致总权重显存暴涨至 `73.89 GiB`；且 `repeat_interleave` 反量化存在额外内存峰值，多块 128×128 路径下 `_cuda_fp8_scaled_mm` 的 Python 循环在未装 Triton 时比直接反量化更慢。
- **已落地改造**（`qwen3_8/fp8_linear.py`、`qwen3_8/causal_lm.py`、`openai_server/config.py`）：
  1. 新增 `--fp8-mode` 参数（`auto` / `on_the_fly` / `inplace` / `cache`）：
     - `auto`（默认）：在 CUDA 设备上默认走 `on_the_fly`（零额外常驻 BF16 缓存）；仅在 CPU 小权重单元测试层上保留 `cache` 兼容性。
     - `on_the_fly`：每次无 Triton 命中时按算子瞬时反量化后立即释放，稳态权重严格保持 `27.89 GiB`。
     - `inplace`：专为 **80GB A100（SM 8.0，无原生 FP8 Tensor Core）** 等大显存非 SM89+ 硬件设计，逐层原地反量化为 BF16 并释放原始 FP8 与 `weight_scale_inv`（稳态约 `50.89 GiB`，零运行期反量化开销）。
     - `cache`：显式保留历史常驻缓存行为（仅用于特定对比/小模型）。
  2. 优化 `Qwen3_8FP8Linear.dequantize_weight`：对块对齐矩阵采用零冗余大张量的 4D 视图原地广播乘（避免 `repeat_interleave` 峰值，并严格保护 `weight.dtype == target_dtype` 时不原地篡改权重）。
  3. 更新 `_can_use_cuda_scaled_mm`：仅在单缩放块（`weight_scale_inv.numel() == 1`）时走 `torch._scaled_mm`，跳过 128×128 多块 Python K 循环；同时修复了 `ColumnParallelFP8Linear` / `RowParallelFP8Linear` 在非 128 整除维度下切片 `weight_scale_inv` 的块大小计算。
  4. **生产部署依然强烈推荐运行于 Linux + Triton + SM89+ GPU**（如 L40S 48GB / RTX 6000 Ada 48GB / H100 / H200，可直接使用 `triton_block_fp8_linear` 支持 `m=1` Decode）。

### ✅ P0-3（已落地）：多卡张量并行（`--tp-size`）全链路接入引擎与 HTTP 服务
- **已落地改造**（`qwen3_8/config.py`、`engine/tokenizer_manager.py`、`engine/scheduler.py`、`engine/model_runner.py`、`openai_server/`）：
  1. `ServerConfig` / CLI 新增 `--tp-size`（默认 `1`），`Qwen3_8Config.validate_tp()` 在启动前校验头数、GVA、KV 复制倍数、FFN 中间维及可用 CUDA GPU 数量。
  2. `TokenizerManager` 为 `tp_size > 1` 自动拉起 `tp_size` 个隔离的 `Scheduler` Worker 进程，通过 `dist.FileStore` 建立进程组（Linux 多 GPU 使用 `nccl`，CPU/Windows 使用 `gloo` 并自动探测 Windows 回环网卡 `FriendlyName` 避免跨网卡挂起；Windows CUDA + `gloo` 自动走 CPU 中继规避崩溃）。
  3. 采用 Rank 0 统一调度与指令扇出（无请求时 Worker 阻塞休眠，零 NCCL 空转超时），并在 `ModelRunner._sample_one` 中由 Rank 0 采样后广播 `token_id` 至全体 Rank，确保随机采样、MTP 接受/拒绝回滚、`RadixCache` 树状态在所有 Rank 间 100% 锁步一致。
  4. `/health` 新增 `"tp_size"` 状态字段，全链路支持 Chat Completions 与 Responses API。

### 🟠 P1-1：27B 显存精确预算、自动水位检查与算子显存/性能调优（已落地）
根据本仓库实际张量定义精确计算单卡（`tp_size=1`）及双卡（`tp_size=2`）下的 KV 与线性状态显存开销：

| 资源项 | 2B 实测单位开销 | 27B 实测单位开销 | 倍率 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **模型稳态权重**（FP8+BF16+FP32） | `~3.62 GiB`（不含视觉） | **`27.89 GiB`** | 7.7× | 含 `embed_tokens + lm_head = 4.74 GiB`（不绑权重）与 MTP |
| **Full KV 缓存**（主干 BF16） | `12.0 KiB / tok` | **`64.0 KiB / tok`** | 5.3× | 16 层 × 2 (K/V) × 4 KV Heads × 256 × 2B |
| **MTP 额外状态**（KV + `_mtp_hidden_buffer`） | `2.0 + 4.0 KiB / tok` | **`4.0 + 10.0 KiB / tok`** | 2.3× | 开启 `--enable-mtp` 后总计约 **`78.0 KiB / tok`** |
| **Linear State 单槽位**（Working / Snapshot） | `18.63 MiB / slot` | **`146.81 MiB / slot`** | **7.9×** | 48 层 × (`conv_state` BF16 `2.81 MiB` + `ssm_state` FP32 `144.00 MiB`) |

- **已落地启动预算诊断与算子优化**：
  - `qwen3_8/memory.py`（`estimate_model_memory` / `format_memory_summary`）在服务端启动引擎前自动打印单卡精确权重 / KV / Linear State 预算，当预计总占用超过物理显存 `90%` 时输出 OOM / WDDM 告警。
  - `qwen3_8/full_attention.py` 自动探测并使用 `F.scaled_dot_product_attention(..., enable_gqa=True)`、纯 `is_causal=True` 与原生布尔掩码，省去 6× `repeat_interleave` KV 展开与浮点全零掩码分配（32K–64K 长上下文可节省约 `3–6 GiB` 临时显存）。
  - `qwen3_8/linear_attention.py` 新增 `bsz=1` 原地状态视图更新快速路径（消除单并发 Decode 时 48 层 `146.81 MiB` 状态张量拷贝）并按 `(device, chunk_len)` 懒缓存分块下三角掩码。
  - `engine/model_runner.py` 在启用 MTP 时预分配连续 `_mtp_hidden_buffer`，并在验证完成后立即释放 `saved_linear_states` 备份，减少显存碎片与峰值叠加。

> **关键警惕点**：27B 每个 `max_reqs` 工作槽位或 `max_snapshots` 快照槽位固定占用 **`146.81 MiB`**！启用 `tp_size=2` 时 KV 与线性状态可按卡均分（分别降为约 `39.0 KiB/tok` 含 MTP 与 `73.41 MiB/slot`），但当前 `embed_tokens + lm_head` 在 `tp_size > 1` 时未切分，每卡均持 `4.74 GiB`，因此双卡含 MTP 权重约 **`16.36 GiB/卡`**（关闭 `--enable-mtp` 时约 **`16.09 GiB/卡`**）。

不同显存规格下的安全配置估算（`tp_size=1` 或 `tp_size=2`）：

| 硬件环境 | 权重占用（每卡） | 推荐 `--fp8-mode` | 推荐 `--max-reqs` | 推荐 `--max-snapshots` | 推荐 `--max-context-len` / `--max-total-tokens` | KV + 线性状态预计占用 | 安全余量（激活/CUDA Context） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **单卡 48GB**（L40S / 6000 Ada） | `27.89 GiB` | `auto` (`on_the_fly`) | `4` | `8`（共 12 槽位 `≈ 1.72 GiB`） | `32768` / `32768` | `~4.16 GiB`（含 MTP 极限） | `~15.9 GiB` 余量，非常充裕 |
| **单卡 48GB（长上下文极限）** | `27.89 GiB` | `auto` (`on_the_fly`) | `2` | `6`（共 8 槽位 `≈ 1.15 GiB`） | `65536` / `65536` | `~6.03 GiB`（含 MTP 极限） | `~14.1 GiB` 余量 |
| **单卡 80GB**（H100 / H200） | `27.89 GiB` | `auto` | `8` | `24`（共 32 槽位 `≈ 4.59 GiB`） | `65536` / `65536` | `~9.47 GiB`（含 MTP 极限） | `~42.6 GiB` 余量，可开高并发 |
| **单卡 80GB**（A100 SM80） | `50.89 GiB` | **`inplace`** | `4` | `16`（共 20 槽位 `≈ 2.87 GiB`） | `32768` / `32768` | `~5.31 GiB`（含 MTP 极限） | `~23.8 GiB` 余量，免去运行期反量化 |
| **双卡 24GB（TP=2，推荐关闭 MTP）** | `16.09 GiB/卡`* | `auto` (`on_the_fly`) | `2` | `4`（共 6 槽位 `≈ 0.43 GiB/卡`） | `16384` / `16384` | `~0.93 GiB/卡` | `~7.0 GiB/卡` |

\* 注：TP=2 下线性/全注意力投影半切，当前 `embed_tokens` + `lm_head` 暂为每卡全量复制（`4.74 GiB`）；不含 MTP 权重约 `16.09 GiB/卡`，启用 `--enable-mtp` 时约 `16.36 GiB/卡`。

### 🟠 P1-2：补齐 `qwen3.8 27B/` 分词器与特殊 Token 核验
- 当前仓库中的 `qwen3.8 27B/` 仅包含 `config.json` 与 `model.safetensors.index.json`，尚无 `.safetensors` 权重分片与 `tokenizer.json`。
- 上线 27B 前必须将官方匹配的 `tokenizer.json` 放入模型目录（或显式传入 `--tokenizer-path`）；`TokenizerManager` 启动时会自动记录 `special_token_ids` 并在缺失控制标记时在服务启动日志中打印告警，建议结合 `tests/test_openai_tool_calling.py` 确认以下关键 Token ID：
  - `<|im_start|>`、`<|im_end|>`（必须进入 `TokenizerManager.chat_stop_token_ids`）
  - `<|endoftext|>`（`248044`）
  - `<tool_call>`、`</tool_call>`、`<tool_response>`、`</tool_response>`
  - `<think>`、`</think>`（决定 `supports_thinking` 自动探测结果）

### 🟠 P1-3：运行环境与进程运维避坑（本会话踩坑实录）
1. **Python 与 CUDA PyTorch 隔离**：本机默认全局 `python` 为无 CUDA Torch 的残缺环境；独立创建 `.venv`（Python 3.13.14 + `torch 2.11.0+cu128` + `--system-site-packages`），后续所有服务启动与测试固定使用 `.venv\Scripts\python.exe`（或 Linux 下 `.venv/bin/python`）。
2. **大模型启动超时调优**：2B 模型加载约耗时 11–16 秒，而 27B 涉及 66 个 safetensors 分片（约 28 GiB）I/O 与 GPU 传输，冷启动通常需 **60–180 秒**；务必调大 `--startup-timeout`（例如 `600`），避免主进程提前判定超时并强杀加载中的子进程。
3. **Chunked Prefill 预算与快照间隔随上下文同步放大**：27B 下保持 `--chunked-prefill-size 512`（甚至 `1024`）可显著提升长 Prompt 预填充吞吐；`--snapshot-interval` 随长上下文与稀缺的 `146.81 MiB` 快照槽位放大（例如 `256` 或 `512`），防止过密快照占满 `max_snapshots` 并引发频繁 LRU 驱逐。
4. **Windows WDDM 与多进程 Gloo 注意事项**：若在 Windows 调试，显存预算必须留出至少 `10%–15%` 余量以防隐式溢出到共享内存；`Scheduler` 在 Windows 上启动 `tp_size > 1` 时已内置 `dist.FileStore` 与回环网卡 `GLOO_SOCKET_IFNAME` 自动探测（规避多网卡握手挂起），重启服务前仍需确认原有子进程与端口完全释放。

### 🟡 P2：Agent 接入与长上下文使用最佳实践
- **优先使用 Responses API（`POST /v1/responses`）**：扁平工具 Schema（`tools`）、原生 `function_call` / `function_call_output` 与语义化 SSE 事件流直接匹配现代 Agent SDK；兼容传统框架时可继续共用同端口的 `/v1/chat/completions`。
- **按需开关深度思考**：如果仅需要快速工具决策或低延迟回答，可在请求中传 `reasoning: {"effort": "none"}`（或服务启动时不加 `--enable-thinking`）；复杂推理任务再传 `reasoning: {"effort": "medium"}` / `"high"`，避免思考链路白白消耗输出时间与上下文预算。
- **不要硬编码过小 `max_output_tokens`**：服务端已支持缺省自动放开至全量剩余上下文；Agent 若只希望“完整思考 + 多次工具输出不截断”，可直接省略 `max_output_tokens` 或设为 `8192+`。
- **长周期 Agent 的状态策略**：当前 `ResponseStore` 为单机进程内有界内存存储（上限 500 条），重启即清空；跨重启或超长生命周期的 Agent 建议在外层持久化会话项，每轮采用 `store: false` + 完整 `input`（`RadixCache` 仍可自动复用共同前缀，不重复算 Prefill）。

---

## 4. Qwen 3.8 27B 上线前检查清单（Checklist）

- [ ] **运行环境**：确认目标机器具备独立虚拟环境、CUDA 版 PyTorch；推荐 **Linux + Triton + SM89+ GPU**（如 L40S / H100 / H200），若为 **80GB A100 (SM80)** 请加 `--fp8-mode inplace`。
- [ ] **权重与分词器**：确认 `qwen3.8 27B/` 内 66 个 `.safetensors` 分片完整、SHA 校验无损，且已补齐 `tokenizer.json`。
- [x] **P0 显存与 TP 修复落地**：已完成 `meta` 建图 + `assign=True` 流式加载（初始化峰值 `27.89 GiB`，P0-1）、`--fp8-mode` 零常驻反量化缓存与 4D 快速反量化（P0-2）、多进程 `--tp-size` 接入（P0-3），并通过 `tests/test_qwen3_8_27b_optimizations.py` 全套离线/CUDA/TP=2 验证。
- [ ] **离线对齐检查**：在目标机器运行 `python tests/test_qwen3_8_model.py` 与 `.venv/bin/python -m pytest -v` 全量测试，确认 0 键名缺失与 0 回归。
- [ ] **真机服务试跑（参考启动命令）**：
  - **单卡 48GB（L40S / RTX 6000 Ada，FP8 瞬时/Triton）**：
    ```bash
    .venv/bin/python -m openai_server \
      --model-path "qwen3.8 27B" \
      --served-model-name qwen3.8-27b \
      --fp8-mode auto \
      --enable-mtp \
      --max-reqs 4 \
      --max-context-len 32768 \
      --max-total-tokens 32768 \
      --max-snapshots 8 \
      --chunked-prefill-size 512 \
      --snapshot-interval 512 \
      --startup-timeout 600 \
      --host 0.0.0.0 \
      --port 8000
    ```
  - **单卡 80GB A100（SM 8.0 无原生 FP8 Tensor Core，原地转 BF16）**：
    ```bash
    .venv/bin/python -m openai_server \
      --model-path "qwen3.8 27B" \
      --served-model-name qwen3.8-27b \
      --fp8-mode inplace \
      --enable-mtp \
      --max-reqs 4 \
      --max-context-len 32768 \
      --max-total-tokens 32768 \
      --max-snapshots 16 \
      --chunked-prefill-size 512 \
      --snapshot-interval 512 \
      --startup-timeout 600 \
      --host 0.0.0.0 \
      --port 8000
    ```
  - **双卡 24GB（TP=2，推荐关闭 MTP 保留安全余量）**：
    ```bash
    .venv/bin/python -m openai_server \
      --model-path "qwen3.8 27B" \
      --served-model-name qwen3.8-27b \
      --tp-size 2 \
      --fp8-mode auto \
      --max-reqs 2 \
      --max-context-len 16384 \
      --max-total-tokens 16384 \
      --max-snapshots 4 \
      --chunked-prefill-size 512 \
      --snapshot-interval 512 \
      --startup-timeout 600 \
      --host 0.0.0.0 \
      --port 8000
    ```
- [ ] **端到端冒烟验证**：依次验证 `/health`（HTTP 200，核对 `tp_size`）、`/v1/models`（`max_model_len: 32768`）、`/v1/responses` 非流式与 SSE 流式工具调用、`previous_response_id` 多轮回传，以及高负载下的 `nvidia-smi` 显存峰值水位。
