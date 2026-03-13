from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import torch
import open_clip
from PIL import Image
import requests
from io import BytesIO

app = FastAPI()

# OpenCLIP: ViT-B-32 (가볍고 빠르고 품질도 괜찮음)
# : 텍스트 임베딩 & 이미지 임베딩 모두 지원
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
model = model.to(device)
model.eval()

class TextReq(BaseModel):
    text: str

class ImageReq(BaseModel):
    image_url: str

def normalize(v: np.ndarray) -> list[float]:
    v = v / (np.linalg.norm(v) + 1e-12)
    return v.astype(np.float32).tolist()

@app.get("/test")
def testing():
    return {"message": "CLIP server activating", "device": device, "model": MODEL_NAME, "pretrained": PRETRAINED}

# 텍스트 임베딩
@app.post("/embed/text")
def embed_text(req: TextReq):
    with torch.no_grad():
        tokens = tokenizer([req.text]).to(device)
        # 텍스트를 벡터로
        feat = model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    vec = feat[0].detach().cpu().numpy()
    return {"dim": int(vec.shape[0]), "vector": normalize(vec)}

## 이미지 임베딩
@app.post("/embed/image")
def embed_image(req: ImageReq):
    # OpenSearch에서 접근 가능한 public URL이거나, presigned URL이어야 함
    r = requests.get(req.image_url, timeout=10)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content)).convert("RGB")

    with torch.no_grad():
        x = preprocess(img).unsqueeze(0).to(device)
        # 이미지를 벡터로
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    vec = feat[0].detach().cpu().numpy()
    return {"dim": int(vec.shape[0]), "vector": normalize(vec)}