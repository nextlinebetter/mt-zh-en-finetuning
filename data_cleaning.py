import re
from datasets import load_dataset
from model import initialize_tokenizer
from constants import MAX_INPUT_LENGTH, MAX_TARGET_LENGTH

def clean_wmt19_dataset(dataset, max_input_length=MAX_INPUT_LENGTH, max_target_length=MAX_TARGET_LENGTH):

    tokenizer = initialize_tokenizer()

    def clean_text(text):
        if not text or text.strip() == "":
            return None

        # delete redundant blank space
        text = re.sub(r'\s+', ' ', text.strip())
        
        # check invalid chars
        if re.search(r'[^\w\s\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf.,!?;:()\[\]{}\-—\"\'《》]', text):
            return None
            
        return text
    
    def should_keep_sample(example):
        translation = example["translation"]
        if 'en' not in translation or 'zh' not in translation:
            return False
            
        en_text = translation['en']
        zh_text = translation['zh']
        
        en_clean = clean_text(en_text)
        zh_clean = clean_text(zh_text)
        
        if en_clean is None or zh_clean is None:
            return False
            
        # check length
        en_tokens = tokenizer.tokenize(en_clean)
        zh_tokens = tokenizer.tokenize(zh_clean)
        if len(en_tokens) > max_input_length or len(zh_tokens) > max_target_length:
            return False
            
        invalid_patterns = [
            r'\[.*?\]', r'\(.*?\)', r'\{.*?\}',
            r'^test\b', r'^example\b', r'^sample\b',
            r'http[s]?://',
        ]
        
        for pattern in invalid_patterns:
            if re.search(pattern, en_clean, re.IGNORECASE) or re.search(pattern, zh_clean, re.IGNORECASE):
                return False
                
        return True
    
    def process_sample(example):
        translation = example["translation"]
        en_clean = clean_text(translation['en'])
        zh_clean = clean_text(translation['zh'])
        
        return {
            "translation": {
                'en': en_clean,
                'zh': zh_clean
            }
        }

    print(f"Dataset length before cleaning: {len(dataset)}")
    filtered_dataset = dataset.filter(should_keep_sample, num_proc=8)
    print(f"Dataset length after cleaning: {len(filtered_dataset)}")

    processed_dataset = filtered_dataset.map(process_sample, num_proc=8)
    
    return processed_dataset


def quality_check(dataset, tokenizer, num_samples=10):
    print("\n=== Quality Check ===")
    
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]["translation"]
        en_tokens = tokenizer.tokenize(sample['en'])
        zh_tokens = tokenizer.tokenize(sample['zh'])
        
        print(f"\nSample {i+1}:")
        print(f"en: {sample['en']}")
        print(f"zh: {sample['zh']}")
        print(f"# en tokens: {len(en_tokens)}")
        print(f"# zh tokens: {len(zh_tokens)}")
        print("-" * 50)


def analyze_dataset(dataset, tokenizer):
    print("\n=== Stat Analysis ===")
    
    en_lengths = []
    zh_lengths = []
    
    for sample in dataset:
        sample = sample["translation"]
        en_tokens = tokenizer.tokenize(sample['en'])
        zh_tokens = tokenizer.tokenize(sample['zh'])
        en_lengths.append(len(en_tokens))
        zh_lengths.append(len(zh_tokens))
    
    print(f"# total samples: {len(dataset)}")
    print(f"avg length of tokenized en: {sum(en_lengths)/len(en_lengths):.2f} tokens")
    print(f"avg length of tokenized zh: {sum(zh_lengths)/len(zh_lengths):.2f} tokens")
    print(f"max length of tokenized en: {max(en_lengths)} tokens")
    print(f"max length of tokenized zh: {max(zh_lengths)} tokens")
    print(f"# oversized en samples: {sum(1 for x in en_lengths if x > 128)}")
    print(f"# oversized zh samples: {sum(1 for x in zh_lengths if x > 128)}")


if __name__ == "__main__":

    dataset = load_dataset("wmt19", "zh-en")

    tokenizer = initialize_tokenizer()

    dataset["train"] = clean_wmt19_dataset(dataset["train"])

    print(f"\nTest set analysis:")
    analyze_dataset(dataset["validation"], tokenizer)