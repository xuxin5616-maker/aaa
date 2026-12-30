# VisA 微调与 MVTec 对比

在服务器仓库根目录运行 `bash qwen/run_sft_pilot.sh`。脚本只使用 2 号 GPU，依次运行 Qwen2.5-VL-7B-Instruct 和 Qwen3.5-9B。单独跑 9B 可追加 `--models 9b`。

| 运行参数 | VisA 训练 | VisA 验证 | MVTec 测试 |
| --- | ---: | ---: | ---: |
| `--size smoke` | 16 | 4 | 8 |
| `--size pilot`（默认） | 1,024 | 128 | 300 |
| `--size full` | 9,117 | 1,704 | 全部 |

- 使用原来的 `qwen38-gpu` 环境评测。首次运行在 `~/.venvs/maskreview-sft` 创建共享原环境包的虚拟环境，安装 ms-swift 4.6.2 等训练依赖。已有独立训练环境时可设置 `SFT_PYTHON` 为该环境的 Python 绝对路径。
- 要求已有完整的 `MaskReview/VisA/MuSc/metadata.jsonl`。原始 train 和 test 一起使用，保留 cashew 和 pcb1 两个产品类别做验证。种子固定为 42，直接随机抽取，不做类别重采样或加权。MVTec 只用于测试。
- 每阶段 1 轮，BF16，冻结视觉编码器和投影层，语言模型使用 LoRA，rank 16，alpha 32。每次 1 条，累积 8 次梯度。训练时每张图最多 401,408 像素，保持整图。评测沿用 MVTec 的双图输入。
- 第一阶段用打乱选项的四分类提示词，学习率 1e-4。第二阶段载入第一阶段的适配器，学习率 5e-5，按单轮 BBox 提示词输出类别和框。每种错误选面积最大的一个标注框，坐标归一化到 0–1000。
- 两种任务分别和同一基础模型比较，所有模型和阶段共用同一批测试样本及选项顺序。没有额外重试或绘图。定位命中要求预测框和任一同类参考框的 IoU 至少为 0.5。
- 运行目录在 `qwen/outputs/visa_lora_to_mvtec_4class_then_bbox_7b_9b_pilot/`，重跑会生成带版本号的新目录。保留各阶段的 LoRA 权重和预测结果。评测前临时合并一次完整权重，用完自动清理，建议为运行目录预留至少 30 GiB 空间。
- 每个模型完成后更新 `comparison.csv` 与 `comparison.json`。CSV 中训练前后的分数为百分数，`delta_pp` 表示提升的百分点。四分类 Macro-F1 固定对四类取均值，缺失类别的未定义 F1 按零计。小样本结果仅作初步验证。
