"""Reuse a packaged P1 model without training or reading the test labels."""
import pandas as pd
from transformers import Pipeline
from safetensors import safe_open
from safetensors.torch import load_file
from encoder import *

# This Hugging Face pipeline handles either P1 task. Both choose one class.
class Classifier(Pipeline):
    def _sanitize_parameters(self,**kwargs):return {},{},{}
    # 1. Check the input and split it into at most 128 tokens.
    def preprocess(self,text):
        if not isinstance(text,str) or not text.strip():raise ValueError('Enter an English incident description.')
        return self.tokenizer(prefix(self.key,text),truncation=True,max_length=128,return_tensors='pt')
    # 2. Turn the text into one vector and get a raw score for each class.
    def _forward(self,b):
        x=pool(self.key,self.model(**b).last_hidden_state,b['attention_mask'])
        return {'logits':self.head(x)}
    # 3. Softmax makes the scores sum to one. Return the highest label and all scores.
    def postprocess(self,outputs):
        p=outputs['logits'][0].softmax(-1).tolist()
        return dict(label=self.labels[int(np.argmax(p))],scores=dict(zip(self.labels,p)))

def selected(task,folder):
    # Choose from epoch 0 to 3 by validation score only. Keep epoch 0 if best.
    # Read the validation log for this task. No test label is used here.
    d=pd.read_csv(folder/(task+'_epochs.csv'))
    if d.epoch.tolist()!=list(range(4)):raise ValueError('Incomplete training log.')
    # Rank by validation score, then lower loss, then the earlier round.
    return int(d.sort_values(['selection','val_loss','epoch'],ascending=[False,True,True]).epoch.iloc[0])

# Build a model for a demo or a test. The caller chooses the weights folder.
def build(task,which='selected',folder=ROOT/'results'):
    if task not in CHOICE:raise ValueError('Use incident_type or asset_type')
    # Epoch 0 can win. In that case, load the baseline.
    if which=='selected':which='tuned' if selected(task,folder) else 'base'
    if which not in ('tuned','base'):raise ValueError('Use selected, base or tuned.')
    key=CHOICE[task];tok,net=load(key)
    f=str(folder/f'{task}_{which}.safetensors')
    # Check that these weights belong to the right task and encoder version.
    with safe_open(f,framework='pt') as reader:meta=reader.metadata()
    if meta['task']!=task or meta['revision']!=MODELS[key][1]:raise ValueError('Model mismatch.')
    # Restore the class order used in training so each score has the right name.
    labels=meta['labels'].split('|')
    head=torch.nn.Linear(net.config.hidden_size,len(labels))
    sd=load_file(f)
    # Load the saved final block and output layer on top of the base encoder.
    for k,m in [('block',net.encoder.layer[-1]),('head',head)]:
        m.load_state_dict({j.split('.',1)[1]:a for j,a in sd.items() if j.startswith(k+'.')})
    # Switch off training features such as dropout for predictions.
    pipe=Classifier(model=net.eval(),tokenizer=tok,framework='pt',task='text-classification',device=-1)
    pipe.key=key;pipe.labels=labels;pipe.head=head.eval();pipe.epoch=int(meta['epoch'])
    return pipe
