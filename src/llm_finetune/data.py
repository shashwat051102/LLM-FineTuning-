from datasets import load_dataset, concatenate_datasets

def extract_text(batch):
    if 'text' in batch and batch['text']:
        return batch['text']
    if 'question' in batch and 'context' in batch:
        return f"Q: {batch['question']}\nA: {batch['context']}"
    if 'dialog' in batch and batch['dialog']:
        return '\n'.join(batch['dialog'])
    if 'article' in batch and 'highlights' in batch:
        return f"{batch['article']}\nTLDR: {batch['highlights']}"
    if 'document' in batch and 'summary' in batch:
        return f"{batch['document']}\nSummary: {batch['summary']}"
    if 'abstract' in batch and batch['abstract']:
        art = batch.get('article', '')
        if art:
            return f"Abstract: {batch['abstract']}\n\n{art[:1000]}"
        return f"Abstract: {batch['abstract']}"
    if 'review' in batch and batch['review']:
        return batch['review']
    if 'title' in batch and 'answers' in batch:
        ans = batch['answers']
        if isinstance(ans, list) and len(ans) > 0:
            first = ans[0]
            if isinstance(first, dict) and 'text' in first:
                return f"{batch['title']}\nAnswer: {first['text']}"
        if isinstance(ans, dict) and 'text' in ans:
            return f"{batch['title']}\nAnswer: {ans['text']}"
    for v in batch.values():
        if isinstance(v, str) and len(v) > 10:
            return v
    return None

def load_multi_dataset(dataset_entries, max_samples, seed):
    sets = []
    for e in dataset_entries:
        try:
            ds = load_dataset(e.name, e.config) if e.config else load_dataset(e.name)
            split = 'train' if 'train' in ds else list(ds.keys())[0]
            train_data = ds[split]
            if len(train_data) > max_samples:
                train_data = train_data.select(range(max_samples))
            mapped = train_data.map(lambda x: {'text': extract_text(x)}, remove_columns=train_data.column_names)
            mapped = mapped.filter(lambda x: x['text'] is not None and len(x['text']) > 20)
            if len(mapped) > 0:
                sets.append(mapped)
        except Exception:
            pass
    if len(sets) == 0:
        raise ValueError('no datasets loaded')
    combined = concatenate_datasets(sets)
    split_data = combined.train_test_split(test_size=0.02, seed=seed)
    return split_data['train'], split_data['test']
