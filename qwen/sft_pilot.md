# VisA 微调与 MVTec 对比

在服务器仓库根目录运行全量双卡实验。

```bash
bash qwen/run_sft_pilot.sh --gpus 2,7 --size full
```

GPU 2 独立跑 Qwen2.5-VL-7B-Instruct，GPU 7 同时跑 Qwen3.5-9B。卡号按 `--models` 顺序分配，每个子进程只看见自己的 `cuda:0`。每张卡都需要独立装下模型。脚本启动时会打印各卡的名称和可用显存。两边使用相同的数据清单，详细日志分别在本次运行目录的 `7b/run.log` 和 `9b/run.log`。

单卡顺序运行可用 `--gpus 2`（默认）。只运行 9B 可用 `--models 9b --gpus 7`。

| 运行参数 | VisA 训练 | VisA 验证 | MVTec 测试 |
| --- | ---: | ---: | ---: |
| `--size smoke` | 16 | 4 | 8 |
| `--size pilot` | 1,024 | 128 | 300 |
| `--size full`（默认） | 9,117 | 1,704 | 全部 |

- 使用原来的 `qwen38-gpu` 环境评测。训练使用 `~/.venvs/maskreview-sft`，启动脚本会安装或更新到 ms-swift 4.6.2 和 datasets 4.8.4，检查 `List(Json())` 后再进行评测。若手动设置了 `SFT_PYTHON`，脚本只检查该环境，不会自动安装依赖。
- 训练中断后可追加 `--reuse-base qwen/outputs/上次的运行目录名`。脚本会校验模型路径、测试样本、选项顺序和指标，复制可用的基础模型评测结果，重新运行缺失的评测。训练从第一阶段开始，新结果写入新目录，原目录保留。
- 要求已有完整的 `MaskReview/VisA/MuSc/metadata.jsonl`。原始 train 和 test 一起使用，保留 cashew 和 pcb1 两个产品类别做验证。种子固定为 42，仅 smoke 和 pilot 会抽样，均不做类别重采样或加权。MVTec 只用于测试。
- 每阶段 1 轮，BF16，冻结视觉编码器和投影层，语言模型使用 LoRA，rank 16，alpha 32。每次 1 条，累积 8 次梯度。训练时每张图最多 401,408 像素，保持整图。评测沿用 MVTec 的双图输入。
- 第一阶段用打乱选项的四分类提示词，学习率 1e-4。第二阶段载入第一阶段的适配器，学习率 5e-5，按单轮 BBox 提示词输出类别和框。每种错误选面积最大的一个标注框，坐标归一化到 0–1000。
- 两种任务分别和同一基础模型比较，所有模型和阶段共用同一批测试样本及选项顺序。没有额外重试或绘图。定位命中要求预测框和任一同类参考框的 IoU 至少为 0.5。
- 全量运行目录在 `qwen/outputs/visa_lora_to_mvtec_4class_then_bbox_7b_9b_full/`，重跑会生成带版本号的新目录。保留各阶段的 LoRA 权重和预测结果。评测前临时合并完整权重，用完自动清理。建议为运行目录预留单卡 30 GiB、双卡 60 GiB 磁盘空间。
- 每个模型完成后更新 `comparison.csv` 与 `comparison.json`。CSV 中训练前后的分数为百分数，`delta_pp` 表示提升的百分点。四分类 Macro-F1 固定对四类取均值，缺失类别的未定义 F1 按零计。小样本结果仅作初步验证。
