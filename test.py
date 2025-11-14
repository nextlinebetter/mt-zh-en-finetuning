from model import initialize_model, initialize_tokenizer

model = initialize_model()
tokenizer = initialize_tokenizer()

# id = tokenizer.get_lang_id("en")
# print(id, type(id))

chinese_text = "生活就像一盒巧克力。"

tokenizer.src_lang = "zh"

model.generation_config.forced_bos_token_id=tokenizer.get_lang_id("en")

encoded_zh = tokenizer(chinese_text, return_tensors="pt")
# generated_tokens = model.generate(**encoded_zh, forced_bos_token_id=tokenizer.get_lang_id("en"))
generated_tokens = model.generate(**encoded_zh)
print(tokenizer.batch_decode(generated_tokens, skip_special_tokens=True))