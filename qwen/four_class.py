"""Four-class MuSc review tables for a complete run or a saved comparison CSV."""

import csv
from collections import defaultdict
from html import escape

from score_mask_review import CLASS_LABELS, CLASSES, PREDICTION_LABELS, summarize, write_json


METHODS = {
    "shuffled": "仅四分类",
    "localization_bbox": "直接输出边界框",
    "localization_grid": "直接输出九宫格",
    "localization_bbox_two_stage": "两阶段边界框",
    "localization_grid_two_stage": "两阶段九宫格",
}


def four_class_metrics(predictions, labels):
    # Use the same scorer as run_mask_review, including its treatment of invalid answers.
    result = summarize(predictions, labels)
    matrix = result["confusion_matrix"]
    return {
        "samples": result["samples"], "correct": result["correct"], "accuracy": result["accuracy"],
        "invalid_answers": result["invalid_answers"],
        "confusion_matrix": {
            code: {pred: matrix[label][CLASS_LABELS[pred]] for pred in CLASSES}
            for code, label in CLASS_LABELS.items()
        },
        "invalid_by_truth": {
            code: matrix[label][PREDICTION_LABELS["INVALID"]] for code, label in CLASS_LABELS.items()
        },
        "by_class": result["by_class"],
    }


def collect_tables(path):
    # Each method is its own experiment. Do not count a sample once for every method
    # when computing that method's overall accuracy.
    modes = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if columns[:4] != ["origin_path", "mask", "mode", "expected"] or len(columns) < 5:
            raise ValueError(f"Expected a mask review comparison with model columns in {path}")
        tags = columns[4:]
        if len(tags) != len(set(tags)):
            raise ValueError(f"Duplicate model columns in {path}")
        for row in reader:
            key = row["origin_path"], row["mask"]
            samples = modes[row["mode"]]
            if key in samples or row["expected"] not in CLASSES:
                raise ValueError(f"Duplicate sample or invalid label at {path}:{reader.line_num}")
            samples[key] = row
    if not modes:
        raise ValueError(f"No predictions in {path}")

    tables = {tag: {} for tag in tags}
    for mode, samples in modes.items():
        labels = {key: row["expected"] for key, row in samples.items()}
        groups = defaultdict(dict)
        for key, label in labels.items():
            parts = key[0].replace("\\", "/").split("/")
            if len(parts) < 4 or parts[-3] != "test" or not parts[-4]:
                raise ValueError(f"Expected <product>/test/<defect>/<image>, got {key[0]!r}")
            groups[parts[-4]][key] = label
        for tag in tags:
            # The CSV contains canonical answers after reversing the choice shuffle.
            predictions = {key: {"ans": row[tag]} for key, row in samples.items()}
            tables[tag][mode] = {
                "overall": four_class_metrics(predictions, labels),
                "by_category": {
                    product: four_class_metrics(predictions, groups[product]) for product in sorted(groups)
                },
            }
    return tables


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def write_four_class(out_dir):
    source = out_dir / "mask_review_comparison.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Expected a completed suite with {source}")
    tables = collect_tables(source)
    write_json(out_dir / "four_class.json", tables)
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MuSc 过漏检四分类</title><style>
body{max-width:1080px;margin:30px auto;padding:0 16px;color:#203448;font:15px/1.6 system-ui,sans-serif}
section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;margin:0 0 20px}
th,td{border:1px solid #d7dfe6;text-align:right;padding:6px 10px;font-variant-numeric:tabular-nums}
th{background:#f0f4f7}summary{cursor:pointer;padding:10px 0;font-weight:bold}
details{border-top:1px solid #ccd7df}a{color:#17627d}</style><body>
<h1>MuSc 过漏检四分类</h1>
<p>行是真实类别，列是模型预测。A 无过漏检，B 仅过检，C 仅漏检，D 过检与漏检并存。</p>
<p>无效回答单独列出，计入准确率分母。指标无法计算时显示“—”。每种方式独立统计。</p>
<p><a href="four_class.csv">下载统计表 CSV</a>　<a href="four_class.json">查看 JSON</a></p>"""]
    with (out_dir / "four_class.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "category", "model", "samples", "correct", "accuracy", "truth",
                         "pred_A", "pred_B", "pred_C", "pred_D", "invalid", "support", "precision", "recall", "f1"])
        for mode, first in next(iter(tables.values())).items():
            html.append(f"<h2>{escape(METHODS.get(mode, mode))}</h2>")
            for category in [None, *first["by_category"]]:
                caption = escape(category) if category else "全部产品"
                opened = "" if category else " open"
                html.append(f"<details{opened}><summary>{caption}</summary><section><table>"
                            "<tr><th>模型</th><th>正确 / 总数</th><th>准确率</th><th>真实</th>"
                            "<th>预测 A</th><th>预测 B</th><th>预测 C</th><th>预测 D</th>"
                            "<th>无效</th><th>样本数</th><th>精确率</th><th>召回率</th><th>F1</th></tr>")
                for tag, report in tables.items():
                    group = report[mode]
                    info = group["by_category"][category] if category else group["overall"]
                    correct, total, accuracy = info["correct"], info["samples"], info["accuracy"]
                    for code in CLASSES:
                        metrics = info["by_class"][code]
                        counts = [info["confusion_matrix"][code][pred] for pred in CLASSES]
                        counts.extend([info["invalid_by_truth"][code], metrics["support"]])
                        rates = [metrics[k] for k in ("precision", "recall", "f1")]
                        writer.writerow([mode, category or "ALL", tag, total, correct, accuracy,
                                         code, *counts, *rates])
                        html.append("<tr>")
                        if code == "A":
                            html.append(f'<th rowspan="4">{escape(tag.upper())}</th>'
                                        f'<td rowspan="4">{correct} / {total}</td>'
                                        f'<td rowspan="4">{percent(accuracy)}</td>')
                        html.append(f"<th>{code}</th>" + "".join(f"<td>{n}</td>" for n in counts)
                                    + "".join(f"<td>{percent(v)}</td>" for v in rates) + "</tr>")
                html.append("</table></section></details>")
    html.append("</body></html>")
    path = out_dir / "four_class.html"
    path.write_text("\n".join(html), encoding="utf-8")
    print(f"Four-class report: {path}", flush=True)
    return tables
