import os, sys, torch
from torch.utils.data import DataLoader
from datasets import Dataset

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..'))
src_dir = os.path.join(base_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from llm_finetune.config import ConfigLoader
from llm_finetune.model import load_tokenizer, tokenize_dataset
from llm_finetune.metrics import perplexity, bits_per_token

def collate(batch):
    return {k: torch.stack([item[k] for item in batch]) for k in batch[0].keys()}

def main():
    if len(sys.argv) < 3:
        print('usage: python evaluate.py <model_dir> <text_file>')
        return
    model_dir = sys.argv[1]
    text_file = sys.argv[2]
    with open(text_file,'r',encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    ds = Dataset.from_dict({'text': lines})
    cfg_loader = ConfigLoader(os.path.join(base_dir,'src','config','training.yaml'), os.path.join(base_dir,'src','config','datasets.yaml'))
    train_cfg = cfg_loader.load_training()
    tokenizer = load_tokenizer(train_cfg.model, train_cfg.max_seq_length)
    tokenized = tokenize_dataset(ds, tokenizer, train_cfg.max_seq_length)
    dl = DataLoader(tokenized, batch_size=train_cfg.batch_size, collate_fn=collate)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map='auto')
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(model.device) for k,v in batch.items()}
            out = model(**batch)
            if torch.isnan(out.loss) or torch.isinf(out.loss):
                continue
            n_tokens = batch['attention_mask'].sum().item()
            total_loss += out.loss.item() * n_tokens
            total_tokens += n_tokens
    if total_tokens == 0:
        print('no tokens evaluated')
        return
    avg_loss = total_loss / total_tokens
    print('loss', avg_loss)
    print('perplexity', perplexity(avg_loss))
    print('bits_per_token', bits_per_token(avg_loss))

if __name__ == '__main__':
    main()
