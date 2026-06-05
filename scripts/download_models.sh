#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES=""
DIR="${1:-./models}"
mkdir -p "$DIR"
echo "Downloading models to $DIR..."
python3 -c "
from sentence_transformers import SentenceTransformer
import os
for name, mid in [('camembert-sts','dangvantuan/sentence-camembert-large'),
    ('multi-minilm','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'),
    ('labse','sentence-transformers/LaBSE'),('e5-large','intfloat/multilingual-e5-large')]:
    d=os.path.join('$DIR',name)
    if not os.path.exists(d):
        print(f'  Downloading {mid}...')
        SentenceTransformer(mid,device='cpu').save(d)
"
python3 -c "
from huggingface_hub import snapshot_download
import os
for name, repo in [('qwen2.5-7b','Qwen/Qwen2.5-7B-Instruct'),('mistral-7b','mistralai/Mistral-7B-Instruct-v0.3')]:
    d=os.path.join('$DIR',name)
    if not os.path.exists(d) or len(os.listdir(d))<3:
        print(f'  Downloading {repo}...')
        snapshot_download(repo_id=repo,local_dir=d)
"
echo "Done!" && du -sh "$DIR"/*
