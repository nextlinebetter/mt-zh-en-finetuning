from peft import LoraConfig, get_peft_model, TaskType

def get_lora_model(model):
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.2,  # 0.1
        target_modules=[
            "q_proj", "v_proj"
        ],
        bias="none",
    )
    return get_peft_model(model, lora_config)