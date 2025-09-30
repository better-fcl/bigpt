# ner_with_reversible_qwen3.py
import torch
import numpy as np
from typing import Dict, Any, Union, Tuple

from transformers import (
    AutoTokenizer,
    AutoConfig,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model
from seqeval.metrics import f1_score, precision_score, recall_score, accuracy_score
from transformers.trainer_utils import EvalPrediction
import torch.nn.init as init
import argparse
import os

# ===== import our bidirectional model =====
from bidirectional_qwen3_token_classification import (
    Qwen3ForBidirectionalTokenClassification,
)

def parse_args():
    parser = argparse.ArgumentParser(description="Train NER model with bidirectional Qwen3")

    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--validation_data', type=str, required=True)
    parser.add_argument('--test_data', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True, help="Qwen3 base or SFT checkpoint")
    parser.add_argument('--save_path', type=str, required=True)
    parser.add_argument('--final_save_path', type=str, required=True)
    parser.add_argument('--learning_rate', type=float, default=2e-4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_train_epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_steps', type=int, default=500)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--metric_for_best_model', type=str, required=True, help="loss, f1, accuracy")
    parser.add_argument('--finetuning_way', type=str, required=True, choices=["only_score","lora_qv"])
    return parser.parse_args()

args = parse_args()

# ============ IO helpers ============
def read_conll_file(file_path):
    with open(file_path, "r") as f:
        content = f.read().strip()
    sentences = content.split("\n\n")
    data = []
    for sentence in sentences:
        tokens = sentence.split("\n")
        token_data = [tok.split() for tok in tokens]
        data.append(token_data)
    return data

train_data = read_conll_file(args.train_data)
validation_data = read_conll_file(args.validation_data)
test_data = read_conll_file(args.test_data)

# build labels
label_list = sorted(list(set([tok[3] for sent in train_data for tok in sent])))
label_map = {label: i for i, label in enumerate(label_list)}
id2label = {i: l for l, i in label_map.items()}

def convert_to_dataset(data, label_map):
    formatted = {"tokens": [], "ner_tags": []}
    for sent in data:
        tokens = [tok[0] for tok in sent]
        tags = [label_map[tok[3]] for tok in sent]
        formatted["tokens"].append(tokens)
        formatted["ner_tags"].append(tags)
    return Dataset.from_dict(formatted)

datasets = DatasetDict(
    dict(
        train=convert_to_dataset(train_data, label_map),
        validation=convert_to_dataset(validation_data, label_map),
        test=convert_to_dataset(test_data, label_map),
    )
)

# device & seed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_seed(seed:int):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
set_seed(args.seed)

# ===== tokenizer (Qwen3) =====
tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ===== model config & init =====
config = AutoConfig.from_pretrained(
    args.model_path,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label_map,
)

model = Qwen3ForBidirectionalTokenClassification.from_pretrained(
    args.model_path,
    config=config,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)
model.config.pad_token_id = tokenizer.pad_token_id
if getattr(model, "generation_config", None) is not None:
    model.generation_config.pad_token_id = tokenizer.pad_token_id

# ===== finetune policy =====
if args.finetuning_way == "only_score":
    for p in model.parameters():
        p.requires_grad = False
    for p in model.score.parameters():
        p.requires_grad = True
    init.xavier_uniform_(model.score.weight)
    init.zeros_(model.score.bias)

elif args.finetuning_way == "lora_qv":
    lora_config = LoraConfig(
        task_type="TOKEN_CLS",
        r=16,
        lora_alpha=32,
        target_modules=["q_proj","v_proj"],
        lora_dropout=0.1,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# ===== preprocess =====
def tokenize_and_align_labels(examples: Dict[str, Any]) -> Dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding=True,
    )

    # reversed path
    examples["reversed_tokens"] = [toks[::-1] for toks in examples["tokens"]]
    tokenized_rev = tokenizer(
        examples["reversed_tokens"],
        truncation=True,
        is_split_into_words=True,
        padding=True,
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized["labels"] = labels
    tokenized["input_ids_reversed"] = tokenized_rev["input_ids"]
    tokenized["attention_mask_reversed"] = tokenized_rev["attention_mask"]
    return tokenized

tokenized_datasets = datasets.map(tokenize_and_align_labels, batched=True)

def data_collator(features):
    import torch
    input_ids = [torch.tensor(f["input_ids"]) for f in features]
    attention_mask = [torch.tensor(f["attention_mask"]) for f in features]
    labels = [torch.tensor(f["labels"]) for f in features]
    input_ids_rev = [torch.tensor(f["input_ids_reversed"]) for f in features]
    attn_mask_rev = [torch.tensor(f["attention_mask_reversed"]) for f in features]

    pad_id = tokenizer.pad_token_id
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_id)
    attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    input_ids_rev = torch.nn.utils.rnn.pad_sequence(input_ids_rev, batch_first=True, padding_value=pad_id)
    attn_mask_rev = torch.nn.utils.rnn.pad_sequence(attn_mask_rev, batch_first=True, padding_value=0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_ids_reversed": input_ids_rev,
        "attention_mask_reversed": attn_mask_rev,
        "labels": labels,
    }

def compute_metrics(eval_prediction: Union[Tuple, EvalPrediction]):
    if isinstance(eval_prediction, EvalPrediction):
        predictions, labels = eval_prediction.predictions, eval_prediction.label_ids
    else:
        predictions, labels = eval_prediction

    preds = np.argmax(predictions, axis=2)
    true_preds = [
        [label_list[p] for (p,l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(preds, labels)
    ]
    true_labels = [
        [label_list[l] for (p,l) in zip(pred, lab) if l != -100]
        for pred, lab in zip(preds, labels)
    ]
    return dict(
        accuracy=accuracy_score(true_labels, true_preds),
        precision=precision_score(true_labels, true_preds),
        recall=recall_score(true_labels, true_preds),
        f1=f1_score(true_labels, true_preds),
    )

# ===== training args =====
training_args = TrainingArguments(
    output_dir=args.save_path,
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    save_strategy="steps",
    save_steps=args.save_steps,
    save_safetensors=True,
    learning_rate=args.learning_rate,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    num_train_epochs=args.num_train_epochs,
    lr_scheduler_type="cosine",
    seed=args.seed,
    metric_for_best_model=args.metric_for_best_model,
    weight_decay=0.01,
    bf16=torch.cuda.is_available(),
    remove_unused_columns=True,
)

trainer = Trainer(
    model=model,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    args=training_args,
)

trainer.train()
trainer.save_model(args.final_save_path)

# evaluation on splits
pred_train = trainer.predict(tokenized_datasets["train"])
pred_val   = trainer.predict(tokenized_datasets["validation"])
pred_test  = trainer.predict(tokenized_datasets["test"])

print("--------------------")
print("Training Performance:", pred_train.metrics)
print("--------------------")
print("Validation Performance:", pred_val.metrics)
print("--------------------")
print("Test Performance:", pred_test.metrics)
print("--------------------")
