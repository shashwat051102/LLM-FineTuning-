import os, sys, torch, yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model(path):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map='auto')

def resolve_defaults_from_yaml():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..'))
    with open(os.path.join(base_dir,'src','config','training.yaml'),'r',encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    model_dir = os.path.join(cfg['output_dir'], 'final')
    prompts = cfg.get('sample_prompts') or ["Hello"]
    return model_dir, prompts[0]

def main():
    if len(sys.argv) >= 2:
        model_dir = sys.argv[1]
        prompt = sys.argv[2] if len(sys.argv) > 2 else 'The future of AI'
    else:
        model_dir, prompt = resolve_defaults_from_yaml()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = load_model(model_dir)
    model.eval()
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=128, do_sample=True, temperature=0.7, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(out[0], skip_special_tokens=True))

if __name__ == '__main__':
    main()
