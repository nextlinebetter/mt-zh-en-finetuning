from datasets import Dataset, DatasetDict, IterableDataset, IterableDatasetDict, load_dataset, concatenate_datasets
from transformers import DataCollatorForSeq2Seq

from constants import MAX_INPUT_LENGTH, MAX_TARGET_LENGTH
from utils import SEED


def build_dataset() -> DatasetDict | Dataset | IterableDatasetDict | IterableDataset:
    """
    Build the dataset.

    Returns:
        The dataset.

    NOTE: You can replace this with your own dataset. Make sure to include
    the `validation` split and ensure that it is the same as the test split from the WMT19 dataset,
    Which means that:
        raw_datasets["validation"] = load_dataset('wmt19', 'zh-en', split="validation")
    """
    NUM_SAMPLES_EACH = 130_0000
    wmt17_train = load_dataset("wmt17", "zh-en", split="train").shuffle(seed=SEED).select(range(NUM_SAMPLES_EACH))
    wmt18_train = load_dataset("wmt18", "zh-en", split="train").shuffle(seed=SEED).select(range(NUM_SAMPLES_EACH))
    wmt19_train = load_dataset("wmt19", "zh-en", split="train").shuffle(seed=SEED).select(range(NUM_SAMPLES_EACH))
    combined_train = concatenate_datasets([wmt17_train, wmt18_train, wmt19_train])

    def add_unique_key(example):
        example["trans_zh"] = example["translation"]["zh"]
        return example

    train_dataset = combined_train.map(
        function=add_unique_key,
        num_proc=8,
    )

    seen = set()
    def is_unique(example):
        zh_text = example["trans_zh"]
        if zh_text in seen:
            return False
        seen.add(zh_text)
        return True
    
    train_dataset = train_dataset.filter(is_unique)

    wmt19_test = load_dataset("wmt19", "zh-en", split="validation")
    validation_dataset = wmt19_test

    # NOTE: You should not change the test dataset
    test_dataset = wmt19_test
    return DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset,
        "test": test_dataset
    })


def create_data_collator(tokenizer, model):
    """
    Create data collator for sequence-to-sequence tasks.

    Args:
        tokenizer: Tokenizer object.
        model: Model object.

    Returns:
        DataCollatorForSeq2Seq instance.
    """
    return DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)


def preprocess_function(examples, prefix, tokenizer, max_input_length, max_target_length):
    """
    Preprocess the data.

    Args:
        examples: Examples.
        prefix: Prefix.
        tokenizer: Tokenizer object.
        max_input_length: Maximum input length.
        max_target_length: Maximum target length.

    Returns:
        Model inputs.
    """
    inputs = [prefix + ex["zh"] for ex in examples["translation"]]
    targets = [ex["en"] for ex in examples["translation"]]

    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True)
    labels = tokenizer(text_target=targets, max_length=max_target_length, truncation=True)

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def preprocess_data(raw_datasets: DatasetDict, tokenizer) -> DatasetDict:
    """
    Preprocess the data.

    Args:
        raw_datasets: Raw datasets.
        tokenizer: Tokenizer object.

    Returns:
        Tokenized datasets.
    """
    tokenized_datasets: DatasetDict = raw_datasets.map(
        function=lambda examples: preprocess_function(
            examples=examples,
            prefix="",
            tokenizer=tokenizer,
            max_input_length=MAX_INPUT_LENGTH,
            max_target_length=MAX_TARGET_LENGTH,
        ),
        batched=True,
        num_proc=8,
        load_from_cache_file=True,
    )
    return tokenized_datasets
