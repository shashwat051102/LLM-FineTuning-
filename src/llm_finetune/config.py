import yaml, os
from dataclasses import dataclass
from typing import List, Optional
@dataclass
class LoraConfigValues:
    rank: int
    alpha: int
    dropout: float
@dataclass
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    grad_accum: int
    model: str
    lora: LoraConfigValues
    target_modules: List[str]
    weight_decay: float
    warmup_steps: int
    max_seq_length: int
    seed: int
    max_samples_per_dataset: int
    precision: str
    max_grad_norm: float
    enable_wandb: bool
    wandb_project: str
    wandb_entity: Optional[str]
    output_dir: str
    save_best: bool
    sample_prompts: List[str]
@dataclass
class DatasetEntry:
    name: str
    config: Optional[str]
@dataclass
class DatasetConfig:
    datasets: List[DatasetEntry]
class ConfigLoader:
    def __init__(self, training_path: str, datasets_path: str):
        self.training_path = training_path
        self.datasets_path = datasets_path
    def load_training(self) -> TrainingConfig:
        with open(self.training_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)
        lora_raw = raw['lora']
        lora = LoraConfigValues(rank=lora_raw['rank'], alpha=lora_raw['alpha'], dropout=lora_raw['dropout'])
        return TrainingConfig(
            epochs=raw['epochs'], batch_size=raw['batch_size'], learning_rate=raw['learning_rate'], grad_accum=raw['grad_accum'],
            model=raw['model'], lora=lora, target_modules=raw['target_modules'], weight_decay=raw['weight_decay'], warmup_steps=raw['warmup_steps'],
            max_seq_length=raw['max_seq_length'], seed=raw['seed'], max_samples_per_dataset=raw['max_samples_per_dataset'], precision=raw['precision'],
            max_grad_norm=raw['max_grad_norm'], enable_wandb=raw['enable_wandb'], wandb_project=raw['wandb']['project'], wandb_entity=raw['wandb']['entity'],
            output_dir=raw['output_dir'], save_best=raw['save_best'], sample_prompts=raw['sample_prompts'])
    def load_datasets(self) -> DatasetConfig:
        with open(self.datasets_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)
        entries = [DatasetEntry(name=e['name'], config=e['config']) for e in raw['datasets']]
        return DatasetConfig(datasets=entries)
