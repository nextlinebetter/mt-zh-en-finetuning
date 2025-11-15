from model import initialize_model, initialize_tokenizer
from peft import LoraConfig, get_peft_model, TaskType

model = initialize_model()
tokenizer = initialize_tokenizer()

# for name, module in model.named_modules():
#     print(f"{name}: {type(module).__name__}")

lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=[
        "q_proj", "v_proj", "out_proj",  # 注意力机制的核心
        "fc1", "fc2"  # 前馈网络
    ],
    bias="none",
)
model = get_peft_model(model, lora_config)

model.print_trainable_parameters()