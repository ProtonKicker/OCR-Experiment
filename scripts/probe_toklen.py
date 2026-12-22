"""Probe: token lengths of the QAT training samples through the processor."""
import glob, os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from transformers import AutoProcessor

proc = AutoProcessor.from_pretrained("zai-org/GLM-OCR")

def msg_pair(label):
    return [
        {"role": "user",
         "content": [{"type": "image"},
                     {"type": "text", "text": "Extract all text from this image."}]},
        {"role": "assistant", "content": label},
    ]

tot = 0
for png in sorted(glob.glob("artifacts/train/*.png"))[:21]:
    from PIL import Image
    im = Image.open(png).convert("RGB")
    lab_path = png[:-4] + ".txt"
    with open(lab_path, encoding="utf-8") as fh:
        label = fh.read().strip()
    msgs = msg_pair(label)
    full_s = proc.apply_chat_template(msgs, tokenize=False)
    ex = proc(text=[full_s], images=[im], padding=False, return_tensors="pt")
    n = ex["input_ids"].shape[1]
    tot += 1
    print(f"{os.path.basename(png):16s} label_len={len(label):5d} input_ids_len={n}")
print("total parsed:", tot)