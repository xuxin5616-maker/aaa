"""Side-by-side MVTec results. All links stay inside the run directory."""

import csv
from html import escape
import json
from urllib.parse import quote

from score_mask_review import write_json


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def write_pairs(out_dir, first, second):
    if len(first) != len(second):
        raise ValueError("Different numbers of zero-shot predictions")
    counts = {"both_correct": 0, "only_9b_correct": 0, "only_27b_correct": 0, "both_wrong": 0}
    with (out_dir / "zero_shot_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["origin_path", "category", "gt", "expected", "9b", "27b", "result"])
        for a, b in zip(first, second):
            if any(a[key] != b[key] for key in ("origin_path", "image", "subset", "gt", "expected")):
                raise ValueError(f"Zero-shot samples do not match at {a['origin_path']}")
            if a["correct"] == b["correct"]:
                result = "both_correct" if a["correct"] else "both_wrong"
            else:
                result = "only_9b_correct" if a["correct"] else "only_27b_correct"
            counts[result] += 1
            writer.writerow([a["origin_path"], a["subset"], a["gt"], a["expected"],
                             a["ans"], b["ans"], result])
    return counts


def bar(value, color):
    if value is None:
        return "<td>—</td>"
    width = percent(value)
    return (f'<td><div style="background:linear-gradient(to right,{color} {width},transparent {width})">'
            f'{width}</div></td>')


def gallery(out_dir, reviews, first, second):
    """Link the four existing three-panel PNGs per mask without copying any images."""
    pairs = {a["origin_path"]: [a["expected"], a["ans"], b["ans"]] for a, b in zip(first, second)}
    cases = {}
    methods = []
    for name, result in reviews.items():
        loc = result.get("localization")
        if not loc:
            continue
        style = "直接" if loc["question_style"] == "direct" else "两阶段"
        shape = "边界框" if loc["mode"] == "bbox" else "九宫格"
        methods.append(f"{style} · {shape}")
        path = out_dir / "9b" / name / "qwen_mvtec_musc_predictions.json"
        for row in json.loads(path.read_text(encoding="utf-8")):
            origin = row["origin_path"]
            key = (origin, row["mask"])
            case = cases.setdefault(key, {"name": origin, "pair": pairs[origin], "views": []})
            case["views"].append(quote(f'9b/{name}/{row["visualization"]}'))
    data = json.dumps(list(cases.values()), ensure_ascii=False).replace("<", "\\u003c")
    options = "".join(f"<option>{label}</option>" for label in methods)
    return f"""<h2>逐图复核</h2>
<select id="filter"><option>全部样本</option><option>两模型判断不一致</option>
<option>至少一个模型判断错误</option></select>
<select id="method">{options}</select>
<button id="prev">上一张</button> <button id="next">下一张</button>
<p id="caption"></p>
<a id="full" target="_blank" rel="noopener"><img id="preview" style="width:100%" alt="原图、预测 mask、真实 mask"></a>
<script type="application/json" id="cases">{data}</script>""" + """
<script>
const byId = key => document.getElementById(key)
const all = JSON.parse(byId('cases').textContent)
const labels = {A:'异常', B:'正常', INVALID:'无效'}
let selected = all, index = 0
function show() {
  const item = selected[index]
  byId('full').hidden = !item
  if (!item) {
    byId('caption').textContent = '没有符合条件的样本'
    return
  }
  const [truth, small, large] = item.pair.map(value => labels[value])
  byId('caption').textContent = (index+1) + ' / ' + selected.length + '　' + item.name +
    '　真实 ' + truth + '　9B ' + small + '　27B ' + large
  const url = item.views[byId('method').selectedIndex]
  byId('full').href = url
  byId('preview').src = url
}
byId('filter').onchange = function () {
  selected = all.filter(({pair:[gt,a,b]}) => [true, a!==b, gt!==a || gt!==b][this.selectedIndex])
  index = 0
  show()
}
byId('prev').onclick = () => { if (index > 0) { index--; show() } }
byId('next').onclick = () => { if (index+1 < selected.length) { index++; show() } }
byId('method').onchange = show
show()
</script>"""


def write_report(out_dir):
    def read(path):
        return json.loads((out_dir / path).read_text(encoding="utf-8"))

    tags = ("9b", "27b")
    models = {tag: read(f"{tag}/zero_shot_v0/metrics.json") for tag in tags}
    predictions = [read(f"{tag}/zero_shot_v0/predictions.json") for tag in tags]
    counts = write_pairs(out_dir, *predictions)
    reviews = read("9b/reviews.json")
    write_json(out_dir / "summary.json", {
        "zero_shot_v0": models, "paired_results": counts, "9b_reviews": reviews,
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
<h2>单图异常判断 · Triad 0-shot v0</h2>
<p>只输入原图。A 为异常，B 为正常。无效回答计错，异常图计入漏报，正常图计入误报。</p>
<section><table><tr><th>模型</th><th>样本</th><th>准确率</th><th>精确率</th><th>召回率</th>
<th>正常识别率</th><th>F1</th><th>误报</th><th>漏报</th><th>无效</th></tr>"""]
    for tag, result in models.items():
        row = result["overall"]
        print(f"{tag} v0: accuracy={percent(row['accuracy'])} recall={percent(row['recall'])} "
              f"TNR={percent(row['tnr'])} F1={percent(row['f1'])}")
        rates = "".join(f"<td>{percent(row[k])}</td>" for k in ("accuracy", "precision", "recall", "tnr", "f1"))
        html.append(f'<tr><td><a href="{tag}/zero_shot_v0/metrics.json">{tag.upper()}</a></td>'
                    f'<td>{row["samples"]}</td>{rates}<td>{row["fp"]}</td><td>{row["fn"]}</td>'
                    f'<td>{row["invalid_answers"]}</td></tr>')
    html.append(f"""</table></section><p>两者都对 {counts['both_correct']}　仅 9B 对 {counts['only_9b_correct']}
　仅 27B 对 {counts['only_27b_correct']}　两者都错 {counts['both_wrong']}　
<a href="zero_shot_comparison.csv">逐图对照 CSV</a></p>
<h2>过漏检复核 · 9B</h2><p>点击定位方式查看三联图，依次为原图、预测 mask 和真实 mask。
橙色表示过检，蓝色表示漏检。框按 IoU ≥ 0.5 计命中，九宫格按真实错误区域中心所在格计命中。</p>
<section><table><tr><th>方式</th><th>四分类准确率</th><th>过检 F1</th>
<th>漏检 F1</th><th>定位命中率</th><th>命中 / 应定位</th></tr>""")
    for name, result in reviews.items():
        loc = result.get("localization")
        label, hits, accuracy = "仅分类", "—", "—"
        if loc:
            method = "直接" if loc["question_style"] == "direct" else "两阶段"
            shape = "边界框" if loc["mode"] == "bbox" else "九宫格"
            label = f'<a href="9b/{name}/{loc["visualizations"]}/">{method} · {shape}</a>'
            hits = f'{loc["hits"]} / {loc["support"]}'
            accuracy = percent(loc["accuracy"])
        html.append(f'<tr><td>{label}</td><td>{percent(result["accuracy"])}</td>'
                    f'<td>{percent(result["false_alarm"]["f1"])}</td><td>{percent(result["miss"]["f1"])}</td>'
                    f'<td>{accuracy}</td><td>{hits}</td></tr>')
    html.append("</table></section>")
    html.append(gallery(out_dir, reviews, *predictions))
    html.append("""<h2>各产品单图准确率</h2><section><table>
<tr><th>产品</th><th>样本</th><th>9B</th><th>27B</th></tr>""")
    for name, small in models["9b"]["by_category"].items():
        large = models["27b"]["by_category"][name]
        html.append(f'<tr><td>{escape(name)}</td><td>{small["samples"]}</td>'
                    + bar(small["accuracy"], "#b5ebdf") + bar(large["accuracy"], "#cedffc") + "</tr>")
    html.append('</table></section><p><a href="summary.json">完整指标 JSON</a> · '
                '<a href="run.json">模型路径与提示词</a></p></body></html>')
    path = out_dir / "report.html"
    path.write_text("\n".join(html), encoding="utf-8")
    print(f"Report: {path}")
