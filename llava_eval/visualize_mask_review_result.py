import os
import json
from collections import Counter


mode_ans="choice_ans"
pre_json_path = "/home/yz/xxy/code/mask_review/Triad-mask-review/outputs/llava_revview.json"

tru_json_path = "/home/yz/xxy/data/datasets/json/Triad_eval_musc_maskreview.json"


default_label_map = {
    "A":"No false alarm and no miss",
    "B":"False alarm only",
    "C":"Miss only",
    "D":"Both a false alarm and a miss"
}

def load_data(json_path,field):
    with open(json_path,"r",encoding="utf-8") as f:
        datas=json.load(f)
    results={}
    for data in datas:
        key=data["origin_path"]
        if key in results:
            raise ValueError(f"the same sample {key} occured twice")
        results[key]=data[field] if field !="ans" else default_label_map[data[field]]
    return results
def main():
    if mode_ans=="choice_ans":
        pre_field="ans"
    elif mode_ans=="content_ans":
        pre_field="content_ans"
    else:
        raise ValueError(f"don't have the mode :{mode_ans}")

    pre_datas=load_data(pre_json_path,pre_field)
    tru_datas=load_data(tru_json_path,"mask_review")
    if pre_datas.keys()!=tru_datas.keys():
        raise ValueError("key not same")
    counts=Counter()
    for key in tru_datas:
        counts[(tru_datas[key],pre_datas[key])]+=1
    print(counts)

if __name__=="__main__":
    main()