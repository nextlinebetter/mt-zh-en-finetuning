from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback, GenerationConfig

from constants import OUTPUT_DIR, MODEL_CHECKPOINT
from evaluation import compute_metrics


def create_training_arguments() -> TrainingArguments:
    """
    Create and return the training arguments for the model.

    Returns:
        Training arguments for the model.

    NOTE: You can change the training arguments as needed.
    # Below is an example of how to create training arguments. You are free to change this.
    # ref: https://huggingface.co/transformers/main_classes/trainer.html#transformers.TrainingArguments
    """
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,  # 2
        per_device_train_batch_size=10,  # 8
        per_device_eval_batch_size=28,
        learning_rate=2e-5,  # 1e-4
        weight_decay=0.,  # 0.01
        warmup_steps=1000,  # or warmup_ratio
        logging_steps=100,
        save_steps=1000,  # 1000
        eval_strategy="steps",
        eval_steps=500,  # 500
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,  # True
        max_grad_norm=1.0,
        predict_with_generate=False,  # True
        bf16=True,  # fp16
        gradient_accumulation_steps=4,
        dataloader_num_workers=4,
        save_only_model=True,
        # for tensorboard
        logging_dir='./logs/' + MODEL_CHECKPOINT + '/lora-finetuned-cleaned-dataset',
    )

    return training_args


def create_data_collator(tokenizer, model):
    """
    Create data collator for sequence-to-sequence tasks.

    Args:
        tokenizer: Tokenizer object.
        model: Model object.

    Returns:
        DataCollatorForSeq2Seq instance.

    NOTE: You are free to change this. But make sure the data collator is the same as the model.
    """
    return DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)


def build_trainer(model, tokenizer, tokenized_datasets) -> Trainer:
    """
    Build and return the trainer object for training and evaluation.

    Args:
        model: Model for sequence-to-sequence tasks.
        tokenizer: Tokenizer object.
        tokenized_datasets: Tokenized datasets.

    Returns:
        Trainer object for training and evaluation.

    NOTE: You are free to change this. But make sure the trainer is the same as the model.
    """

    model.generation_config.forced_bos_token_id = tokenizer.get_lang_id("en")

    data_collator = create_data_collator(tokenizer, model)
    training_args: TrainingArguments = create_training_arguments()

    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda eval_preds: compute_metrics(eval_preds, tokenizer),
        # for early stopping
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )
