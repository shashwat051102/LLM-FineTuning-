import os, time, yaml, torch, wandb, numpy as np
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from collections import defaultdict

def main():
    with open(os.path.join('src','config','training.yaml'),'r',encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join('src','config','datasets.yaml'),'r',encoding='utf-8') as f:
        ds_cfg = yaml.safe_load(f)
    run_config = {
        'epochs': cfg['epochs'],'batch_size': cfg['batch_size'],'learning_rate': cfg['learning_rate'],'grad_accum': cfg['grad_accum'],'model': cfg['model'],
        'lora_rank': cfg['lora']['rank'],'lora_alpha': cfg['lora']['alpha'],'lora_dropout': cfg['lora']['dropout'],'target_modules': cfg['target_modules'],
        'weight_decay': cfg['weight_decay'],'warmup_steps': cfg['warmup_steps'],'max_seq_length': cfg['max_seq_length'],'seed': cfg['seed'],
        'max_samples_per_dataset': cfg['max_samples_per_dataset'],'precision': cfg['precision'],'optimizer': 'AdamW','max_grad_norm': cfg['max_grad_norm'],
        'sample_prompts': cfg['sample_prompts']
    }
    dataset_sources = [(e['name'], e['config']) for e in ds_cfg['datasets']]
    if os.environ.get('WANDB_API_KEY'):
        os.environ['WANDB_MODE'] = 'online'
        wandb.login(relogin=True, force=True)
    run = wandb.init(project=(cfg.get('wandb',{}) or {}).get('project','neo-lora-training'), tags=['lora','gpt-neo','multi-dataset'], config=run_config)
    def extract_text(batch):
        try:
            if 'text' in batch and batch['text']:
                return batch['text']
            if 'question' in batch and 'context' in batch:
                return f"Q: {batch['question']}\nA: {batch['context']}"
            if 'dialog' in batch:
                return '\n'.join(batch['dialog']) if batch['dialog'] else None
            if 'article' in batch and 'highlights' in batch:
                return f"{batch['article']}\nTLDR: {batch['highlights']}"
            if 'document' in batch and 'summary' in batch:
                return f"{batch['document']}\nSummary: {batch['summary']}"
            if 'abstract' in batch and batch['abstract']:
                article_text = batch.get('article','')
                if article_text:
                    return f"Abstract: {batch['abstract']}\n\n{article_text[:1000]}"
                return f"Abstract: {batch['abstract']}"
            if 'review' in batch and batch['review']:
                return batch['review']
            if 'title' in batch and 'answers' in batch:
                answers = batch['answers']
                if isinstance(answers,list) and len(answers)>0:
                    if isinstance(answers[0],dict) and 'text' in answers[0]:
                        return f"{batch['title']}\nAnswer: {answers[0]['text']}"
                if isinstance(answers,dict) and 'text' in answers:
                    return f"{batch['title']}\nAnswer: {answers['text']}"
            for value in batch.values():
                if isinstance(value,str) and len(value)>10:
                    return value
        except Exception:
            return None
        return None
    datasets = []
    for name, config_ds in dataset_sources:
        try:
            ds = load_dataset(name, config_ds) if config_ds else load_dataset(name)
            split = 'train' if 'train' in ds else list(ds.keys())[0]
            train_data = ds[split]
            max_samples = run_config['max_samples_per_dataset']
            if len(train_data) > max_samples:
                train_data = train_data.select(range(max_samples))
            new = train_data.map(lambda x: {'text': extract_text(x)}, remove_columns=train_data.column_names, num_proc=1)
            new = new.filter(lambda x: x['text'] is not None and len(x['text'])>20)
            if len(new)>0:
                datasets.append(new)
        except Exception:
            continue
    if len(datasets)==0:
        raise ValueError('no datasets')
    combined = concatenate_datasets(datasets)
    combined = combined.train_test_split(test_size=0.02, seed=run_config['seed'])
    train_ds = combined['train']
    val_ds = combined['test']
    tokenizer = AutoTokenizer.from_pretrained(run_config['model'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    def tokenize(batch):
        result = tokenizer(batch['text'], truncation=True, padding='max_length', max_length=run_config['max_seq_length'], return_tensors=None)
        result['labels'] = result['input_ids'].copy()
        return result
    train_ds = train_ds.map(tokenize, batched=True, remove_columns=['text'])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=['text'])
    train_ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    val_ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    def collate_fn(batch):
        return {'input_ids': torch.stack([b['input_ids'] for b in batch]), 'attention_mask': torch.stack([b['attention_mask'] for b in batch]), 'labels': torch.stack([b['labels'] for b in batch])}
    train_dl = DataLoader(train_ds, batch_size=run_config['batch_size'], shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=run_config['batch_size'], collate_fn=collate_fn)
    dtype = torch.float16 if str(run_config['precision']).lower() == 'float16' else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(run_config['model'], torch_dtype=dtype, device_map='auto')
    lora_cfg = LoraConfig(r=run_config['lora_rank'], lora_alpha=run_config['lora_alpha'], lora_dropout=run_config['lora_dropout'], target_modules=run_config['target_modules'], task_type='CAUSAL_LM', bias='none')
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=run_config['learning_rate'], weight_decay=run_config['weight_decay'], eps=1e-8)
    total_steps = len(train_dl) * run_config['epochs']
    warmup_steps = run_config['warmup_steps']
    def get_lr(step):
        if step < warmup_steps:
            return run_config['learning_rate'] * (step / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return run_config['learning_rate'] * (1 - progress)
    sample_prompts = run_config['sample_prompts']
    global_step = 0
    ema_value = None
    checkpoint_history = []
    MAX_TRAINING_TIME = 4 * 60 * 60
    training_start_time = time.time()
    training_complete = False
    best_val_loss = float('inf')
    for epoch in range(run_config['epochs']):
        if training_complete:
            break
        model.train()
        epoch_loss = 0
        epoch_steps = 0
        for batch_idx, batch in enumerate(train_dl):
            elapsed_time = time.time() - training_start_time
            if elapsed_time >= MAX_TRAINING_TIME:
                training_complete = True
                break
            step_start = time.time()
            global_step += 1
            current_lr = get_lr(global_step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / run_config['grad_accum']
            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad()
                continue
            loss.backward()
            if global_step % run_config['grad_accum'] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), run_config['max_grad_norm'])
                optimizer.step()
                optimizer.zero_grad()
            step_time = time.time() - step_start
            n_tokens = batch['attention_mask'].sum().item()
            token_loss_value = outputs.loss.item()
            epoch_loss += token_loss_value
            epoch_steps += 1
            ema_value = token_loss_value if ema_value is None else 0.9 * ema_value + 0.1 * token_loss_value
            ppl = float(np.exp(min(token_loss_value, 20.0)))
            bpt = float(token_loss_value / np.log(2))
            run.log({'step': global_step,'epoch': epoch,'train/token_loss': token_loss_value,'train/ema_token_loss': ema_value,'train/ppl': ppl,'train/bpt': bpt,'train/lr': current_lr})
        model.eval()
        total_val_loss = 0
        total_tokens = 0
        total_batches = 0
        losses_by_length = defaultdict(list)
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                outputs = model(**batch)
                if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                    continue
                n_tokens = batch['attention_mask'].sum().item()
                batch_loss = outputs.loss.item()
                total_val_loss += batch_loss * n_tokens
                total_tokens += n_tokens
                total_batches += 1
                seq_lengths = batch['attention_mask'].sum(dim=1)
                for seq_len in seq_lengths:
                    length_bucket = (seq_len.item() // 50) * 50
                    losses_by_length[length_bucket].append(batch_loss)
        if total_tokens > 0 and total_batches > 0:
            val_loss = total_val_loss / total_tokens
            val_ppl = float(np.exp(min(val_loss, 20.0)))
            val_bpt = float(val_loss / np.log(2))
            ppl_by_length = {f"val/ppl_by_length_{k}": float(np.exp(min(np.mean(v), 20.0))) for k, v in losses_by_length.items() if v}
            def gen_samples(model, tokenizer, prompts, max_length=50):
                model.eval()
                samples = []
                with torch.no_grad():
                    for prompt in prompts:
                        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
                        outputs = model.generate(**inputs, max_length=max_length, num_return_sequences=1, do_sample=True, temperature=0.7, pad_token_id=tokenizer.eos_token_id)
                        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
                        samples.append({'prompt': prompt, 'generated': generated})
                return samples
            sample_outputs = gen_samples(model, tokenizer, sample_prompts)
            val_examples_table = wandb.Table(columns=['prompt', 'generated_text'], data=[[s['prompt'], s['generated']] for s in sample_outputs])
            val_metrics = {'val/token_loss': val_loss,'val/sequence_loss': val_loss,'val/ppl': val_ppl,'val/bpt': val_bpt,'val/n_tokens': total_tokens,'val/n_batches': total_batches,'val/n_sequences': total_tokens // run_config['max_seq_length'] if run_config['max_seq_length']>0 else 0,'val/examples': val_examples_table,**ppl_by_length}
            run.log(val_metrics)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_name = f"checkpoint_best_epoch_{epoch}"
                checkpoint_path = os.path.join(cfg['output_dir'], checkpoint_name)
                os.makedirs(checkpoint_path, exist_ok=True)
                model.save_pretrained(checkpoint_path)
                tokenizer.save_pretrained(checkpoint_path)
                checkpoint_history.append({'epoch': epoch,'step': global_step,'val_loss': val_loss,'val_ppl': val_ppl,'path': checkpoint_path,'is_best': True})
                run.log({'train/checkpoint': checkpoint_path,'train/checkpoint_epoch': epoch,'train/checkpoint_step': global_step})
    final_path = os.path.join(cfg['output_dir'], 'final')
    os.makedirs(final_path, exist_ok=True)
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    total_time = time.time() - training_start_time
    run.log({'train/total_steps': global_step,'train/best_val_loss': best_val_loss,'train/total_time_hours': total_time/3600})
    run.finish()

if __name__ == '__main__':
    main()
