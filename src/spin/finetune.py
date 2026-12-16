import tempfile

import numpy as np

from spin.data import SEED

GENERAL_MODEL = "answerdotai/ModernBERT-base"
BIOMEDICAL_MODEL = "thomas-sounack/BioClinical-ModernBERT-base"
# shortcut: conclusions longer than 256 tokens are truncated, raise MAX_LEN if many are
MAX_LEN = 256
EPOCHS = 3
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1


def finetune_predict(train_texts: list[str], train_y: np.ndarray, eval_texts: list[str], model: str) -> np.ndarray:
    """Fine-tune `model` on the training texts, return softmax P(label 1) for eval_texts."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    if not torch.cuda.is_available():
        print("Warning: no GPU found, fine-tuning on CPU will be slow.")
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model)
    encode = lambda texts: tokenizer(list(texts), truncation=True, max_length=MAX_LEN)
    train = encode(train_texts)
    train_rows = [{"input_ids": i, "attention_mask": m, "labels": int(y)}
                  for i, m, y in zip(train["input_ids"], train["attention_mask"], train_y)]
    evaluate = encode(eval_texts)
    eval_rows = [{"input_ids": i, "attention_mask": m} for i, m in zip(evaluate["input_ids"], evaluate["attention_mask"])]

    with tempfile.TemporaryDirectory() as output_dir:
        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            weight_decay=WEIGHT_DECAY,
            warmup_steps=WARMUP_RATIO,  # a float below 1 is read as a ratio of all training steps
            eval_strategy="no",
            save_strategy="no",
            report_to="none",
            seed=SEED,
        )
        classifier = AutoModelForSequenceClassification.from_pretrained(model, num_labels=2)
        trainer = Trainer(model=classifier, args=args, train_dataset=train_rows,
                          data_collator=DataCollatorWithPadding(tokenizer))
        trainer.train()
        logits = trainer.predict(eval_rows).predictions
    del classifier, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
