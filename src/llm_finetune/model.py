import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

def load_tokenizer(model_name, max_seq_length):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    return tok

def build_model(model_name, lora_cfg, target_modules, precision):
    dtype = torch.float16 if precision == 'float16' else torch.float32
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map='auto')
    lora = LoraConfig(r=lora_cfg.rank, lora_alpha=lora_cfg.alpha, lora_dropout=lora_cfg.dropout, target_modules=target_modules, task_type='CAUSAL_LM', bias='none')
    model = get_peft_model(base, lora)
    return model

def tokenize_dataset(dataset, tokenizer, max_length):
    def tk(batch):
        out = tokenizer(batch['text'], truncation=True, padding='max_length', max_length=max_length)
        out['labels'] = out['input_ids'].copy()
        return out
    tokenized = dataset.map(tk, batched=True, remove_columns=['text'])
    tokenized.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    return tokenized
