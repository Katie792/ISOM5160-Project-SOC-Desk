"""Pinned pretrained encoders. Only descriptions are model inputs."""
from pathlib import Path
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
ROOT=Path(__file__).resolve().parent
# Write new runs here so they do not replace the packaged results.
OUT=ROOT/'local_results'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
# Pin a model revision so training and prediction start with the same weights.
MODELS={
 'MiniLM':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41'),
 'E5-small':('intfloat/e5-small-v2','ffb93f3bd4047442299a41ebb6fa998a38507c52'),
 'BGE-small':('BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a')}
# These two P1 choices came from the earlier validation comparison.
CHOICE={'incident_type':'E5-small','asset_type':'MiniLM'}
def load(key):
    repo,rev=MODELS[key]
    # Use a local copy if available. Otherwise load the fixed Hugging Face version.
    if os.environ.get('SOC_ENCODERS'):repo=str(Path(os.environ['SOC_ENCODERS'])/key)
    tok=AutoTokenizer.from_pretrained(repo,revision=rev)
    model=AutoModel.from_pretrained(repo,revision=rev,use_safetensors=True,attn_implementation='eager')
    # Freeze the encoder here. P1 training later unlocks only the last block.
    return tok,model.eval().requires_grad_(False)
# Apply the same input format in training and in the app.
def prefix(key,text):
    return ('query: ' if key=='E5-small' else '')+text
# Turn token vectors into one vector per alert. Ignore padding in the average.
def pool(key,h,m):
    if key=='BGE-small':return F.normalize(h[:,0])
    return F.normalize((h*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True))
# Build features without updating the model.
@torch.no_grad()
def batches(df,key,tok,net,cache=False):
    # Group texts of similar length. Keep row IDs to put predictions back in order.
    order=np.argsort(df.text.str.len().to_numpy(),kind='stable')
    for i in range(0,len(df),32):
        ids=order[i:i+32]
        # Process up to 32 alerts at once. Each alert has a limit of 128 tokens.
        b=tok([prefix(key,t) for t in df.text.iloc[ids]],padding=True,truncation=True,max_length=128,return_tensors='pt')
        raw=net(**b,output_hidden_states=cache)
        # Training reuses the input to the last block. Testing only needs the final vector.
        if cache:yield ids,raw.hidden_states[-2],b.attention_mask,pool(key,raw.last_hidden_state,b.attention_mask)
        else:yield ids,pool(key,raw.last_hidden_state,b.attention_mask)
def save(df,name):
    # Save results as CSV so they can also be opened in Excel.
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n')
