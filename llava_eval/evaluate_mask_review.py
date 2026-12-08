from PIL import Image
import sys

from torch.cuda import temperature
from simple_model_worker import SimpleModelWrapper
import os
import json

sys.path.append("./LLaVA-NeXT/")
MASK_REVIEW_PROMPT = """<image>

<image>
The first image is the original inspection image.
The second image 2 is the detector's prediction for the same image.
White marks regions flagged by the detector. Black marks unflagged regions.

Inspect the entire original image and compare it with the prediction.
A false alarm occurs when the detector flags a normal region as defective.
A miss occurs when a visible defect has no corresponding white region.
Judge at the defect-region level. Ignore minor boundary differences.

Which result describes the prediction?
A. No false alarm and no miss
B. False alarm only
C. Miss only
D. Both a false alarm and a miss

Reply with exactly one letter: A, B, C, or D."""

data_dir=""
data_json_path=""
model_path=""
save_json_path=""

def load_image_mask(image_path,predicted_mask_path):
    image=Image.open(image_path).convert("RGB")
    mask=Image.open(predicted_mask_path).convert("RGB")
    if image.size!=mask.size:
        raise ValueError("image'size is not the same with mask")
    return [image,mask]

def main():
    
    worker=SimpleModelWrapper(model_path=model_path,
                              model_base=None,
                              model_name="llava-onevision-qwen2-7b-ov",
                              device="cuda",
                              image_aspect_ratio="anyres_max_9")
    with open(os.path.join(data_dir,data_json_path),"r",encoding="utf-8") as f:
        datas=[json.loads(line) for line in f if line.strip()]
    for data in datas:
        
        images=load_image_mask(os.path.join(data_dir,data["image"],data["mask"]))
        _,ans=worker.single_qa({"text":MASK_REVIEW_PROMPT,
                                "images":images,
                                "use_pad_when_db":False,
                                "temperature":0.0,
                                "top_p":1.0,
                                "max_new_tokens":8,})
        data["ans"]=ans
    with open(save_json_path,"w",encoding="utf-8") as f:
        json.dump(datas,f,ensure_ascii=False,indent=2)

if __name__=="__main__":
    main()

