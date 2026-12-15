"""One reusable Hugging Face pipeline for English incident descriptions."""
from pathlib import Path
import os,hashlib,json
import torch
from torch import nn
from torch.nn.functional import normalize
from transformers import AutoModel,AutoTokenizer,Pipeline
from safetensors.torch import load_file
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
# Keep the same label order in training, testing and the app.
LABELS=('endpoint','identity','network','config_access')
BASE='sentence-transformers/all-MiniLM-L6-v2'
REV='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
# A category needs a score of at least 0.50. This is a display rule, not a risk level.
THRESHOLD=0.50
# Check the file hash before using a saved model or data file.
def checked(file):
    path=ROOT/file
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((ROOT/'inputs.json').read_text())[file]:
        raise ValueError('File does not match the frozen version: '+file)
    return str(path)

class ResponsePipeline(Pipeline):
    """The head receives a normalized, masked mean of token vectors."""
    def _sanitize_parameters(self,**kwargs):
        return {},{},{}
    # 1. Read only the alert text. Leave out the reference response and P1 labels.
    def preprocess(self,text):
        if not isinstance(text,str) or not text.strip():
            raise ValueError('Provide a nonempty English alert description.')
        return self.tokenizer(text,truncation=True,max_length=128,return_tensors='pt')
    # 2. Average token vectors while ignoring the empty padding positions.
    def _forward(self,inputs):
        hidden=self.model(**inputs).last_hidden_state
        mask=inputs['attention_mask'].unsqueeze(-1)
        pooled=normalize((hidden*mask).sum(1)/mask.sum(1))
        # Sigmoid scores each category separately. Several can apply to one alert.
        return {'scores':self.head(pooled).sigmoid()}
    def postprocess(self,outputs):
        values=outputs['scores'][0].tolist()
        # A dictionary keeps labels associated with scores. A ranked list preserves display order.
        scores=dict(zip(LABELS,values))
        # 3. Rank all four scores, then keep the categories that meet the threshold.
        ranked=sorted(LABELS,key=scores.get,reverse=True)
        selected=[label for label in ranked if scores[label]>=THRESHOLD]
        # Show at most two first. Extra matches stay available. Always require review.
        return dict(scores=scores,display=selected[:2],more=selected[2:],manual_review=True,
                    below_threshold=not selected)

def build_pipeline(tuned=True):
    torch.set_num_threads(4)
    # 4. Load the same MiniLM version used for P2 training.
    src=str(Path(os.environ['SOC_ENCODERS'])/'MiniLM') if os.environ.get('SOC_ENCODERS') else os.getenv('SOC_MINILM',BASE)
    tok=AutoTokenizer.from_pretrained(src,revision=REV)
    model=AutoModel.from_pretrained(src,revision=REV,use_safetensors=True,attn_implementation='eager')
    # Each output is one possible response area.
    head=nn.Linear(model.config.hidden_size,len(LABELS))
    if tuned:
        f=checked('p2/best.safetensors')
        with safe_open(f,framework='pt') as reader:meta=reader.metadata()
        # Use the selection locked before opening either test set.
        choice = ROOT / 'selection.json'
        pick = json.loads(choice.read_text()) if choice.exists() else {'seed':7,'epoch':3}
        if (meta['revision'],meta['seed'],meta['epoch'],meta['labels'])!=(REV,str(pick['seed']),str(pick['epoch']),'|'.join(LABELS)):
            raise ValueError('Unexpected checkpoint.')
        state=load_file(f)
        # Restore both parts changed during fine-tuning.
        for key,part in [('block',model.encoder.layer[-1]),('head',head)]:
            part.load_state_dict({k.split('.',1)[1]:v for k,v in state.items() if k.startswith(key+'.')})
    # For the baseline test, keep the original encoder and load only the fitted head.
    else:head.load_state_dict(load_file(checked('p2/base_head.safetensors')))
    # Wrap the model in a Hugging Face pipeline for prediction.
    pipe=ResponsePipeline(model=model.eval(),tokenizer=tok,framework='pt',task='text-classification',device=-1)
    pipe.head=head.eval()
    return pipe
