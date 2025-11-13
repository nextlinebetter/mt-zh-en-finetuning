from datasets import load_dataset, concatenate_datasets

SEED = 42

def test_dedup_wmt_strict_datasets():
    # 加载训练集
    wmt17 = load_dataset("wmt17", "zh-en", split="train").shuffle(seed=SEED).select(range(130_0000))
    wmt18 = load_dataset("wmt18", "zh-en", split="train").shuffle(seed=SEED).select(range(130_0000))
    wmt19 = load_dataset("wmt19", "zh-en", split="train").shuffle(seed=SEED).select(range(130_0000))

    combined_train = concatenate_datasets([wmt17, wmt18, wmt19])
    print(f"Combined train size before dedup: {len(combined_train)}")

    # 构建唯一 key: zh + en
    def add_zh_en(example):
        example["zh_en"] = example["translation"]["zh"] # + "||" + example["translation"]["en"]
        return example

    combined_train = combined_train.map(add_zh_en, num_proc=8)
    # print(combined_train.cache_files)
    # breakpoint()

    # 去重
    combined_train = combined_train.unique("zh_en")
    print(f"Combined train size after strict dedup: {len(combined_train)}")

if __name__ == "__main__":
    test_dedup_wmt_strict_datasets()
