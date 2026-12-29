# 从 VisA 1cls 构建 MaskReview

把压缩包里的 `maskreview/` 放到服务器的 `/home/yz/xxy/code/musc/` 下。脚本独立运行，不修改 MuSc 仓库中的模型和原始数据。使用已经能运行 MuSc 的 Python 环境，另需 NumPy、Pillow、OpenCV 和 tqdm。

## 运行

```bash
cd /home/yz/xxy/code/musc
python maskreview/build_visa.py --stage check
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -u maskreview/build_visa.py --category candle
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -u maskreview/build_visa.py
```

第一条 Python 命令只读取文件，检查配对、尺寸、异常标注并估算空间。第二条生成完整的 candle 类。第三条处理全部类别，跳过已经完成且输入文件未变的类别。GPU 2 是示例，可改成空闲卡号。一次只启动一个写入同一输出目录的进程。

| 参数 | 默认值或用途 |
| --- | --- |
| `--input-root` | `/home/yz/xxy/data/datasets/VisA_pytorch/1cls` |
| `--musc-root` | `/home/yz/xxy/code/musc`，也可设置环境变量 `MUSC_ROOT` |
| `--output-root` | `/home/yz/xxy/data/datasets/MaskReview` |
| `--clip-cache` | `~/.cache/clip`，传入包含 `ViT-L-14-336px.pt` 的目录。权重缺失时 MuSc 会尝试联网下载 |
| `--stage prepare` | 仅复制原图和异常 GT、生成正常图的空 GT，不需要 GPU |
| `--work-dir` | 临时特征和断点所在磁盘，默认在输出目录内。需要容纳单个类别的四层特征 |
| `--batch-size 2 --ref-chunk 8` | 降低图像编码和距离计算的显存峰值，仍会保留单层全集特征 |
| `--force` | 重新生成所选类别。修改模型代码、替换权重或手动修改了输出文件后可用 |

中断后可重复原命令。尚未完成的类别会重新提取图像特征，并复用已经算完的各层、各邻域的互评分数。程序在一个类别的全部样本写完后才更新索引。

## 输入和输出

直接读取 `<类别>/train/good/`、`<类别>/test/good/`、`<类别>/test/bad/`。异常图按文件主名匹配 `<类别>/ground_truth/bad/<主名>.png`。不读取划分 CSV。保留原图及已有 GT 的文件内容，标注时将非零索引视为缺陷。若输入的 1cls 已经二值化，原有多类标注无法从二值图恢复。

```text
MaskReview/
└── VisA/
    ├── images/<类别>/<train|test>/<good|bad>/<原图文件名>
    ├── gt_masks/<类别>/<train|test>/<good|bad>/<主名>.png
    └── MuSc/
        ├── anomaly_maps/<类别>/<train|test>/<good|bad>/<主名>.npy
        ├── masks/<类别>/<train|test>/<good|bad>/<主名>.png
        ├── metadata.jsonl
        └── config.json
```

每行 JSON 对应一张图，路径相对于 `MaskReview/`。连续图为原图尺寸的 float32，预测掩码为 0/255 单通道 PNG。`gt` 是图像级真实标签，`anomaly_score` 来自 RsCIN。训练模型时只输入原图和预测掩码，避免将 GT、带有 good/bad 的路径或答案作为提示词传入。

## 推理及标注

- 同类的 train 和 test 一起参加 MuSc 互评，保留 `source_split` 供追溯。使用 [MuSc 的 VisA 配置](https://github.com/xrli-U/MuSc/blob/b76b93da8bd3096a99964a96ae29d46f197a0651/scripts/musc.sh#L7-L12)，图像整幅缩放到 518×518，提取第 6、12、18、24 层特征。先为每张参考图求最小块距离，排除自身，再在全类参考图上取最小的 30% 求平均。
- [官方评估](https://github.com/xrli-U/MuSc/blob/b76b93da8bd3096a99964a96ae29d46f197a0651/utils/metrics.py#L43-L51)计算像素 F1 的最大值。为构造训练标签，此处额外采用两折交叉校准。按类别将正常和异常图分别打乱，交替分到两折。每折使用另一折像素 F1 最大的阈值，分数大于等于阈值即为前景。阈值和标签计数保存在 `config.json`。VisA 的 test 也参与了构建，请保留 MVTec 作为独立评测集。
- 预测和 GT 分别求八连通区域。预测区域和 GT 完全没有像素交集时记过检，GT 区域和预测完全没有交集时记漏检。框为原图像素坐标 `[x0, y0, x1, y1]`，右端和下端不含。没有对应错误时框列表为空。`mask_review` 保存完整英文标签。

## 本地自测

在 MuSc 环境中运行 `python maskreview/test_visa.py -v`。测试使用合成图片和随机初始化的小模型，包含与官方 MSM 的数值对照，无需下载预训练权重。若找不到 MuSc，测试会跳过依赖该仓库的部分。
