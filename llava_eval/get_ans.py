import os
import json
from PIL import Image
import cv2
import numpy as np

json_dir = "/home/yz/xxy/data/datasets/Traid_eval_data/mvtec"
json_path = "question_musc.jsonl"
data_root="/home/yz/xxy/data/datasets/MVTec-AD"
saved_json_path="/home/yz/xxy/data/datasets/json/Triad_eval_musc_maskreview.json"
def if_unmatched(mask,query):
    count,labels=cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
    hits=np.bincount(labels[query],minlength=count)
    return bool(np.any(hits[1:]==0))
def judge(pre,tru):
    over=if_unmatched(pre,tru)
    miss=if_unmatched(tru,pre)
    if over and miss:
        return "Both a false alarm and a miss"
    if over:
        return "False alarm only"
    if miss:
        return "Miss only"
    return "No false alarm and no miss"
def main():
    with open(os.path.join(json_dir,json_path),"r",encoding="utf-8") as f:
        datas=[json.loads(line) for line in f if line.strip()]
    for data in datas:
        pre_mask=np.array(Image.open(os.path.join(json_dir,data["mask"])).convert("L"))>0
        if int(data["gt"])==0:
            tru_mask=np.zeros_like(pre_mask)
        else:
            tru_mask=np.array(Image.open(os.path.join(data_root,data["origin_path"].replace("test","ground_truth").replace(".png","_mask.png"))).convert("L"))>0
        data["mask_review"]=judge(pre_mask,tru_mask)
    with open(saved_json_path,"w",encoding="utf-8") as f:
        json.dump(datas,f,ensure_ascii=False,indent=2)

if __name__=="__main__":
    main()