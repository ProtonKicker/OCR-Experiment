"""Check what FastVisionModel.from_pretrained returns for GLM-OCR (2nd element)."""
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from unsloth import FastVisionModel
model, tok = FastVisionModel.from_pretrained("zai-org/GLM-OCR")
print("second elem type:", type(tok))
print("second elem is None:", tok is None)
if tok is not None:
    print("has tokenizer attr:", hasattr(tok, "tokenizer"))
    print(getattr(getattr(tok, "tokenizer", None), "__class__", None))