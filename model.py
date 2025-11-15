from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast, PreTrainedModel, AutoModelForSeq2SeqLM, M2M100ForConditionalGeneration, M2M100Tokenizer

from constants import MODEL_CHECKPOINT
from lora_model import get_lora_model


def initialize_tokenizer() -> PreTrainedTokenizer | PreTrainedTokenizerFast:
    """
    Initialize a tokenizer for sequence-to-sequence tasks.

    Returns:
        A tokenizer for sequence-to-sequence tasks.

    NOTE: You are free to change this. But make sure the tokenizer is the same as the model.
    """
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast = M2M100Tokenizer.from_pretrained(
        pretrained_model_name_or_path=MODEL_CHECKPOINT
    )
    tokenizer.src_lang = "zh"
    tokenizer.tgt_lang = "en"
    return tokenizer


def initialize_model() -> PreTrainedModel:
    """
    Initialize a model for sequence-to-sequence tasks. You are free to change this,
    not only seq2seq models, but also other models like BERT, or even LLMs.

    Returns:
        A model for sequence-to-sequence tasks.

    NOTE: You are free to change this.
    """
    model: PreTrainedModel = M2M100ForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=MODEL_CHECKPOINT
    )
    model = get_lora_model(model)
    model.print_trainable_parameters()
    return model
