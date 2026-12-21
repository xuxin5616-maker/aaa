"""Offline MuSc triptychs for completed, single-turn BBox comparisons."""

import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from run_mask_review import find_image
from score_localization import load_reference_locations, read_mask, render_mask, write_visualization
from score_mask_review import PREDICTION_LABELS, index_rows, match_labels, read_rows


def render_run(out_dir):
    """Read only saved predictions. Never load a checkpoint or alter model answers."""
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    if not run.get("four_class_bbox"):
        raise ValueError("Expected a --four-class-bbox run with single-turn BBox predictions")
    data_root = Path(run["data_root"])
    folders = {tag: out_dir / tag / "localization_bbox" for tag in run["models"]}
    predictions = {}
    for tag, folder in folders.items():
        path = folder / "qwen_mvtec_musc_predictions.json"
        samples = index_rows(read_rows(path))
        if predictions:
            if samples.keys() != first.keys():
                raise ValueError(f"Mismatched image/mask pairs in {path}")
            for key, row in samples.items():
                if row["image"] != first[key]["image"] or int(row["gt"]) != int(first[key]["gt"]):
                    raise ValueError(f"Mismatched image or ground truth for {key} in {path}")
        else:
            first = samples
        predictions[tag] = samples

    labels = match_labels(first, read_rows(Path(run["labels"])), allow_subset=run.get("limit") is not None)
    print(f"Preparing BBox triptychs for {len(first)} samples and {len(folders)} models", flush=True)
    references = load_reference_locations(first, labels, data_root, Path(run["ground_truth_root"]))
    cases = []
    for number, (key, sample) in enumerate(first.items(), 1):
        truth_path, boxes = references[key]
        with Image.open(find_image(data_root, sample["image"])) as source:
            image = source.convert("RGB")
        mask = read_mask(data_root / sample["mask"], image.size)
        truth = Image.new("L", image.size) if truth_path is None else read_mask(truth_path, image.size)
        truth_panel = render_mask(truth, boxes, "bbox")
        label = labels[key]
        views = {}
        for tag, folder in folders.items():
            row = predictions[tag][key]
            answer = row["ans"]
            marks = {kind: [box] for kind, box in row.get("localization", {}).items()}
            # Stable paths keep a second rendering from duplicating thousands of PNGs.
            group = folder / "visualizations" / f"true_{PREDICTION_LABELS[label]}" / f"pred_{PREDICTION_LABELS[answer]}"
            path = group / f"{number:04d}_{Path(sample['image']).stem}.png"
            write_visualization(path, image, render_mask(mask, marks, "bbox"), truth_panel)
            views[tag] = {"answer": answer, "valid": row["localization_valid"],
                          "url": quote(path.relative_to(out_dir).as_posix())}
        cases.append({"image": key[0], "mask": key[1], "truth": label, "views": views})
        if number % 100 == 0 or number == len(first):
            print(f"Visualized {number}/{len(first)}", flush=True)

    # Embed metadata so the index works from file:// with no web server.
    data = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = out_dir / "bbox.html"
    page.write_text(GALLERY.replace("__CASES__", data), encoding="utf-8")
    print(f"BBox gallery: {page}", flush=True)


GALLERY = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MuSc · BBox 逐图复核</title>
<style>
body{max-width:1480px;margin:26px auto;padding:0 18px;font:15px/1.6 system-ui,sans-serif;color:#17304a}
h1{font-size:23px;margin:0}a{color:#05675e}
header,nav,#models,aside{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:14px 0}
header{justify-content:space-between}button,select,input{font:inherit;color:inherit;background:white;
border:1px solid #b9cad6;border-radius:6px;padding:6px 10px}button,select{cursor:pointer}
button[aria-pressed=true]{color:white;background:#203c54;border-color:#203c54}
input{width:5em}#name{overflow-wrap:anywhere;color:#49647a}#warning{color:#9c4500}
.panel{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;background:#edf3f7;padding:8px 0}
img{width:100%;display:block}aside span{border-left:6px solid;padding-left:6px}
</style><body>
<header><h1>MVTec · MuSc 单阶段 BBox 复核</h1><a href="four_class.html">总体混淆矩阵</a></header>
<nav><select id="filter" aria-label="筛选样本">
<option value="all">全部样本</option><option value="disagree">模型判断不一致</option>
<option value="wrong">至少一个模型分类错误</option><option value="invalid">含无效定位回答</option>
</select><button id="prev">上一张</button><button id="next">下一张</button>
<input type="number" min="1" id="jump" aria-label="跳转到第几张"><span id="total"></span></nav>
<div id="name"></div><div id="models"></div><div id="warning"></div>
<div id="viewer">
<div class="panel"><b>原图</b><b>MuSc 预测 Mask + 模型框</b><b>真实 Mask + 参考框</b></div>
<a id="full" target="_blank" rel="noopener"><img id="preview" alt="原图、预测掩码和模型框、真实掩码和参考框"></a>
<aside><span style="border-color:#ff6400">过检</span><span style="border-color:#00a8ff">漏检</span>
点击模型切换同一样本，点击三联图查看原尺寸。</aside></div>
<script type="application/json" id="data">__CASES__</script>
<script>
const el = id => document.getElementById(id)
const cases = JSON.parse(el('data').textContent)
const names = {A:'A 无过漏检',B:'B 仅过检',C:'C 仅漏检',D:'D 过检和漏检并存',INVALID:'无效分类'}
let selected = cases, index = 0, model = Object.keys(cases[0].views)[0]
function show() {
  const row = selected[index]
  el('viewer').hidden = !row
  el('jump').disabled = el('next').disabled = el('prev').disabled = !row
  el('jump').max = selected.length
  el('jump').value = row ? index+1 : ''
  el('total').textContent = '/ ' + selected.length
  el('models').replaceChildren()
  el('warning').textContent = ''
  el('name').textContent = row ? row.image + '　·　' + row.mask : '没有符合条件的样本'
  if (!row) return
  el('models').textContent = '真实类别　' + names[row.truth]
  for (const [tag, view] of Object.entries(row.views)) {
    const button = document.createElement('button')
    button.textContent = tag.toUpperCase() + '　' + names[view.answer]
    button.setAttribute('aria-pressed', tag === model)
    button.onclick = () => { model = tag; show() }
    el('models').append(button)
  }
  const view = row.views[model]
  if (!view.valid) el('warning').textContent = '当前模型的回答格式或定位框无效，仅显示可解析的框。'
  el('full').href = el('preview').src = view.url
}
el('filter').onchange = () => {
  const current = selected[index]
  selected = cases.filter(row => {
    const views = Object.values(row.views)
    switch (el('filter').value) {
      case 'disagree': return new Set(views.map(v => v.answer)).size > 1
      case 'wrong': return views.some(v => v.answer !== row.truth)
      case 'invalid': return views.some(v => !v.valid)
      default: return true
    }
  })
  index = Math.max(0, selected.indexOf(current))
  show()
}
el('prev').onclick = () => { index = (index+selected.length-1)%selected.length; show() }
el('next').onclick = () => { index = (index+1)%selected.length; show() }
el('jump').onchange = () => {
  if (el('jump').value && el('jump').checkValidity()) index = Number(el('jump').value)-1
  show()
}
show()
</script></body></html>"""
