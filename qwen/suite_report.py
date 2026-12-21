"""Side-by-side MVTec results. All links stay inside the run directory."""

import csv
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from four_class import write_four_class
from score_mask_review import index_rows, read_rows, write_json


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def write_pairs(out_dir, tags):
    """Pair by original image, even when several masks refer to the same image."""
    predictions = {}
    for tag in tags:
        rows = read_rows(out_dir / tag / "zero_shot_v0/predictions.json")
        by_path = {row["origin_path"]: row for row in rows}
        if len(rows) != len(by_path) or (predictions and by_path.keys() != predictions[tags[0]].keys()):
            raise ValueError(f"Duplicate or mismatched zero-shot images for {tag}")
        predictions[tag] = by_path
    # Preserve the original two-model CSV and JSON fields.
    prefix = "both" if len(tags) == 2 else "all"
    counts = {f"{prefix}_correct": 0, f"{prefix}_wrong": 0}
    if len(tags) == 2:
        counts.update({f"only_{tag}_correct": 0 for tag in tags})
    else:
        counts["mixed"] = 0
    answers = {}
    with (out_dir / "zero_shot_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["origin_path", "category", "gt", "expected", *tags, "result"])
        for origin, first in predictions[tags[0]].items():
            batch = [predictions[tag][origin] for tag in tags]
            if any(row[k] != first[k] for row in batch for k in ("image", "subset", "gt", "expected")):
                raise ValueError(f"Zero-shot metadata does not match at {origin}")
            choices = [row["ans"] for row in batch]
            answers[origin] = [first["expected"], *choices]
            correct = [tag for tag, ans in zip(tags, choices) if ans == first["expected"]]
            if len(correct) == len(tags):
                result = f"{prefix}_correct"
            elif not correct:
                result = f"{prefix}_wrong"
            else:
                result = f"only_{correct[0]}_correct" if len(tags) == 2 else "mixed"
            counts[result] += 1
            writer.writerow([origin, first["subset"], first["gt"], first["expected"], *choices, result])
    return counts, answers


def bar(value, color):
    if value is None:
        return "<td>—</td>"
    width = percent(value)
    return (f'<td><div style="background:linear-gradient(to right,{color} {width},transparent {width})">'
            f'{width}</div></td>')


def method_name(result):
    loc = result.get("localization")
    if not loc:
        return "仅分类"
    style = "直接" if loc["question_style"] == "direct" else "两阶段"
    shape = "边界框" if loc["mode"] == "bbox" else "九宫格"
    return f"{style} · {shape}"


def write_comparison(out_dir, reviews, labels, answers):
    """Align every model/method by (origin, mask), retaining only relative PNG links."""
    cases = {key: {"name": key[0], "pair": answers[key[0]] if answers else [], "truth": label, "views": []}
             for key, label in labels.items()}
    modes = next(iter(reviews.values()))
    with (out_dir / "mask_review_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["origin_path", "mask", "mode", "expected", *reviews])
        for name, result in modes.items():
            aligned = []
            for tag in reviews:
                path = out_dir / tag / name / "qwen_mvtec_musc_predictions.json"
                indexed = index_rows(read_rows(path))
                if indexed.keys() != labels.keys():
                    raise ValueError(f"Review samples do not match for {tag}/{name}")
                aligned.append(indexed)
            for key, case in cases.items():
                rows = [model_rows[key] for model_rows in aligned]
                choices = [row["ans"] for row in rows]
                writer.writerow([*key, name, labels[key], *choices])
                if "localization" in result:
                    urls = [quote(f'{tag}/{name}/{row["visualization"]}') for tag, row in zip(reviews, rows)]
                    case["views"].append({"answers": choices, "urls": urls})
    return cases


def gallery(cases, reviews, tags):
    modes = next(iter(reviews.values()))
    data = json.dumps(list(cases.values()), ensure_ascii=False).replace("<", "\\u003c")
    options = "".join(f"<option>{method_name(r)}</option>" for r in modes.values() if "localization" in r)
    models = "".join(f"<option>{tag.upper()}</option>" for tag in reviews)
    return f"""<h2>逐图复核</h2>
<select id="filter"><option>全部样本</option><option>单图判断不一致</option>
<option>至少一个模型单图判断错误</option><option>当前方式复核不一致</option></select>
<select id="method">{options}</select><select id="model">{models}</select>
<button id="prev">上一张</button> <button id="next">下一张</button>
<p id="caption"></p><p id="review"></p>
<a id="full" target="_blank" rel="noopener"><img id="preview" style="width:100%" alt="原图、预测 mask、真实 mask"></a>
<script type="application/json" id="tags">{json.dumps([tag.upper() for tag in tags])}</script>
<script type="application/json" id="cases">{data}</script>""" + """
<script>
const byId = key => document.getElementById(key)
const all = JSON.parse(byId('cases').textContent)
const tags = JSON.parse(byId('tags').textContent)
const labels = {A:'异常', B:'正常', INVALID:'无效'}
const classes = {A:'无过漏检', B:'仅过检', C:'仅漏检', D:'过检和漏检并存', INVALID:'无效'}
const current = item => item.views[byId('method').selectedIndex]
let selected = all, index = 0
function show() {
  const item = selected[index]
  byId('full').hidden = !item
  if (!item) {
    byId('caption').textContent = '没有符合条件的样本'
    byId('review').textContent = ''
    return
  }
  const [truth, ...results] = item.pair.map(value => labels[value])
  byId('caption').textContent = (index+1) + ' / ' + selected.length + '　' + item.name +
    '　单图真实 ' + truth + '　' + results.map((ans,i) => tags[i] + ' ' + ans).join('　')
  const view = current(item)
  const model = byId('model')
  byId('review').textContent = '复核真实 ' + classes[item.truth] + '　' +
    view.answers.map((ans,i) => model.options[i].text + ' ' + classes[ans]).join('　') +
    '　当前三联图 ' + model.value
  const url = view.urls[model.selectedIndex]
  byId('full').href = url
  byId('preview').src = url
}
function refilter() {
  const previous = selected[index]
  selected = all.filter(item => {
    const [gt, ...values] = item.pair
    switch (byId('filter').selectedIndex) {
      case 1: return new Set(values).size > 1
      case 2: return values.some(value => value !== gt)
      case 3: return new Set(current(item).answers).size > 1
      default: return true
    }
  })
  index = Math.max(0, selected.indexOf(previous))
  show()
}
byId('prev').onclick = () => { if (index > 0) { index--; show() } }
byId('next').onclick = () => { if (index+1 < selected.length) { index++; show() } }
byId('filter').onchange = byId('method').onchange = refilter
byId('model').onchange = show
show()
</script>"""


def write_report(out_dir, tags, review_tags, labels, *, four_class_only=False):
    def read(path):
        return json.loads((out_dir / path).read_text(encoding="utf-8"))

    counts, answers = ({}, {}) if four_class_only else write_pairs(out_dir, tags)
    reviews = {tag: read(f"{tag}/reviews.json") for tag in review_tags}
    cases = write_comparison(out_dir, reviews, labels, answers)
    tables = write_four_class(out_dir)
    if four_class_only:
        return
    for tag, report in reviews.items():
        for mode, metrics in report.items():
            metrics["by_category"] = tables[tag][mode]["by_category"]
    models = {tag: read(f"{tag}/zero_shot_v0/metrics.json") for tag in tags}
    preview = gallery(cases, reviews, tags)
    write_json(out_dir / "summary.json", {
        "zero_shot_v0": models, "paired_results": counts,
        **{f"{tag}_reviews": report for tag, report in reviews.items()},
    })
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MVTec · Qwen 模型对比</title>
<style>
body{font:15px/1.6 system-ui,sans-serif;color:#162e45;background:#f4f7fa;margin:3% auto;
max-width:1120px;padding:0 18px}h1,h2{line-height:1.3}h2{margin:32px 0 12px}
section{overflow:auto;border-radius:10px}table{background:white;border-collapse:collapse;
width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:8px 12px;border-bottom:1px solid #e6edf3}
td:first-child,th:first-child{text-align:left}th{background:#17374e;color:white}
td div{padding:2px 8px;border-radius:3px}a{color:#066d78}p{color:#435970}
select,button{background:white;border:1px solid #b6c6d2;border-radius:6px;padding:7px 12px;
font:inherit;color:inherit;cursor:pointer;margin-bottom:4px}button:hover{background:#dceff0}
</style><body><h1>MVTec · Qwen 模型对比</h1>
<p><a href="four_class.html">查看全部产品和各产品的过漏检四分类混淆矩阵</a></p>
<h2>单图异常判断 · Triad 0-shot v0</h2>
<p>只输入原图。A 为异常，B 为正常。无效回答计错，异常图计入漏报，正常图计入误报。</p>
<section><table><tr><th>模型</th><th>样本</th><th>准确率</th><th>精确率</th><th>召回率</th>
<th>正常识别率</th><th>F1</th><th>误报</th><th>漏报</th><th>无效</th></tr>"""]
    for tag, result in models.items():
        row = result["overall"]
        print(f"{tag} v0: accuracy={percent(row['accuracy'])} recall={percent(row['recall'])} "
              f"TNR={percent(row['tnr'])} F1={percent(row['f1'])}")
        rates = "".join(f"<td>{percent(row[k])}</td>" for k in ("accuracy", "precision", "recall", "tnr", "f1"))
        model_name = escape(Path(result["model"]).name)
        html.append(f'<tr><td><a href="{tag}/zero_shot_v0/metrics.json">{model_name}</a></td>'
                    f'<td>{row["samples"]}</td>{rates}<td>{row["fp"]}</td><td>{row["fn"]}</td>'
                    f'<td>{row["invalid_answers"]}</td></tr>')
    if len(tags) == 2:
        totals = (f"两者都对 {counts['both_correct']}　两者都错 {counts['both_wrong']}　"
                  + "　".join(f"仅 {tag.upper()} 对 {counts[f'only_{tag}_correct']}" for tag in tags))
    else:
        totals = f"全部答对 {counts['all_correct']}　部分答对 {counts['mixed']}　全部答错 {counts['all_wrong']}"
    html.append(f"""</table></section><p>{totals}　<a href="zero_shot_comparison.csv">逐图对照 CSV</a></p>
<h2>过漏检复核 · MuSc</h2><p>三联图依次为原图、预测 mask 和真实 mask。
橙色表示过检，蓝色表示漏检。框按 IoU ≥ 0.5 计命中，九宫格按真实错误区域中心所在格计命中。</p>
<p><a href="mask_review_comparison.csv">逐样本复核 CSV</a>　A 无过漏检，B 仅过检，C 仅漏检，D 过检和漏检并存。</p>
<section><table><tr><th>方式</th><th>模型</th><th>四分类准确率</th><th>过检 F1</th>
<th>漏检 F1</th><th>定位命中率</th><th>命中 / 应定位</th></tr>""")
    for name in reviews[review_tags[0]]:
        for tag, report in reviews.items():
            result = report[name]
            loc = result.get("localization")
            hits = f'{loc["hits"]} / {loc["support"]}' if loc else "—"
            accuracy = percent(loc["accuracy"]) if loc else "—"
            link = f'{tag}/{name}/qwen_mvtec_musc_metrics.json'
            html.append(f'<tr><td>{method_name(result)}</td><td><a href="{link}">{tag.upper()}</a></td>'
                        f'<td>{percent(result["accuracy"])}</td><td>{percent(result["false_alarm"]["f1"])}</td>'
                        f'<td>{percent(result["miss"]["f1"])}</td><td>{accuracy}</td><td>{hits}</td></tr>')
    html.append("</table></section>")
    html.append(preview)
    columns = "".join(f"<th>{tag.upper()}</th>" for tag in tags)
    html.append(f"""<h2>各产品单图准确率</h2><section><table>
<tr><th>产品</th><th>样本</th>{columns}</tr>""")
    colors = ("#b5ebdf", "#cedffc", "#ffe1a8", "#ebd7fb")
    for name, group in models[tags[0]]["by_category"].items():
        bars = "".join(bar(models[tag]["by_category"][name]["accuracy"], color)
                       for tag, color in zip(tags, colors))
        html.append(f'<tr><td>{escape(name)}</td><td>{group["samples"]}</td>{bars}</tr>')
    html.append('</table></section><p><a href="summary.json">完整指标 JSON</a> · '
                '<a href="run.json">模型路径与提示词</a></p></body></html>')
    path = out_dir / "report.html"
    path.write_text("\n".join(html), encoding="utf-8")
    print(f"Report: {path}")
