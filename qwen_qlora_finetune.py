"""
Qwen2.5-3B-Instruct QLoRA 微调 — 今日头条新闻15分类
运行环境: pytorch conda env (PyTorch 2.7.1+cu118, RTX 4060 6GB)
用法: python qwen_qlora_finetune.py
"""
import os, re, time, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

# 国内用户：通过 ModelScope 下载模型，然后用本地路径加载
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 备用

import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
import jieba

print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB')

# 1. 加载数据
DATA_PATH = r'D:\Desktop\自然语言处理\实训作业\toutiao-text-classfication-dataset-master\toutiao-text-classfication-dataset-master\toutiao_cat_data.txt\toutiao_cat_data.txt'

CATEGORY_MAP = {
    'news_story': '民生故事', 'news_culture': '文化', 'news_entertainment': '娱乐',
    'news_sports': '体育', 'news_finance': '财经', 'news_house': '房产',
    'news_car': '汽车', 'news_edu': '教育', 'news_tech': '科技',
    'news_military': '军事', 'news_travel': '旅游', 'news_world': '国际',
    'stock': '股票', 'news_agriculture': '三农', 'news_game': '电竞游戏'
}
CAT_CN_TO_EN = {v: k for k, v in CATEGORY_MAP.items()}
ALL_CATS_CN = list(CATEGORY_MAP.values())

print('\n=== 加载数据 ===')
ids, codes, cats, titles = [], [], [], []
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        parts = line.split('_!_')
        if len(parts) >= 4:
            ids.append(parts[0]); codes.append(int(parts[1])); cats.append(parts[2]); titles.append(parts[3])
df = pd.DataFrame({'category': cats, 'title': titles})
df['category_cn'] = df['category'].map(CATEGORY_MAP)

# 均衡采样训练集（确保每个类别都有足够样本，同时避免显存溢出）
N_TRAIN_PER_CLASS = 500
N_TEST_PER_CLASS = 80

train_dfs, test_dfs = [], []
for cat in df['category'].unique():
    cat_df = df[df['category'] == cat]
    n_total = len(cat_df)
    n_train = min(N_TRAIN_PER_CLASS, int(n_total * 0.7))
    n_test = min(N_TEST_PER_CLASS, int(n_total * 0.15))
    train_dfs.append(cat_df.iloc[:n_train])
    test_dfs.append(cat_df.iloc[n_train:n_train+n_test])

df_train = pd.concat(train_dfs, ignore_index=True).sample(frac=1, random_state=42)
df_test = pd.concat(test_dfs, ignore_index=True).sample(frac=1, random_state=42)
print(f'训练集: {len(df_train)} 条 ({df_train["category"].nunique()} 类)')
print(f'测试集: {len(df_test)} 条 ({df_test["category"].nunique()} 类)')

# 2. 构建指令微调数据
SYSTEM_PROMPT = f"""你是一个专业的新闻分类助手。请将给定的新闻标题分类到以下类别之一：
{', '.join(ALL_CATS_CN)}
只回答类别名称，不要解释。"""

def format_instruction(title, category_cn):
    """Qwen2.5 ChatML 格式"""
    return f"""<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
标题：{title}<|im_end|>
<|im_start|>assistant
{category_cn}<|im_end|>"""

# 构建训练数据
train_data = []
for _, row in df_train.iterrows():
    train_data.append({
        'text': format_instruction(row['title'], row['category_cn']),
        'category': row['category_cn']
    })

test_data = []
for _, row in df_test.iterrows():
    test_data.append({
        'text': format_instruction(row['title'], row['category_cn']),
        'category': row['category_cn']
    })

print(f'训练样本示例:\n{train_data[0]["text"][:200]}...')

# 3. 加载模型
model_dir = r'D:\models\Qwen2.5-0.5B-Instruct'

print('\n=== 加载 Qwen2.5-0.5B (fp16) ===')
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.float16,
    device_map='auto',
    trust_remote_code=True,
)

model.gradient_checkpointing_enable()
model.config.use_cache = False

# 4. 配置 LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    bias='none',
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 5. Tokenize 数据
def tokenize_fn(examples):
    """Tokenize 文本，labels 同 input_ids（标准语言模型训练）"""
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        max_length=128,           # 标题+分类标签很短，128足够
        padding=False,
    )
    tokenized['labels'] = [ids.copy() for ids in tokenized['input_ids']]
    return tokenized

train_dataset = Dataset.from_list(train_data)
test_dataset = Dataset.from_list(test_data)

print('\n=== Tokenizing ===')
train_dataset = train_dataset.map(tokenize_fn, batched=True, batch_size=100, remove_columns=['text', 'category'])
test_dataset = test_dataset.map(tokenize_fn, batched=True, batch_size=100, remove_columns=['text', 'category'])

# 6. 训练
OUTPUT_DIR = r'D:\Desktop\自然语言处理\实训作业\qwen_qlora_output'

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=8,                        # 0.5B 模型可用更大batch
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=2,                        # effective batch = 8×2 = 16
    learning_rate=2e-4,
    warmup_ratio=0.1,
    lr_scheduler_type='cosine',
    logging_steps=20,
    eval_strategy='steps',
    eval_steps=100,
    save_strategy='steps',
    save_steps=200,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    greater_is_better=False,
    fp16=True,
    gradient_checkpointing=True,
    report_to='none',
    dataloader_num_workers=0,
    remove_unused_columns=False,
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

print(f'\n=== 开始 QLoRA 微调 ===')
t0 = time.time()
trainer.train()
train_time = time.time() - t0
print(f'\n训练完成! 总耗时: {train_time/60:.1f} 分钟')

# 7. 保存模型
adapter_path = os.path.join(OUTPUT_DIR, 'adapter')
model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)
print(f'LoRA adapter 已保存到: {adapter_path}')

# 8. 评估
print('\n=== 测试集评估 ===')
from sklearn.metrics import accuracy_score, classification_report

y_true, y_pred = [], []
model.eval()

for i, row in df_test.iterrows():
    prompt = f"""<|im_start|>system
{SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
标题：{row['title']}<|im_end|>
<|im_start|>assistant
"""
    inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=128).to('cuda')

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            temperature=0.1,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    # 提取预测的类别（取第一个匹配的）
    pred_cat = None
    for cat_cn in ALL_CATS_CN:
        if cat_cn in response:
            pred_cat = cat_cn
            break

    y_true.append(row['category_cn'])
    y_pred.append(pred_cat if pred_cat else '未知')

    if (i + 1) % 100 == 0:
        acc = accuracy_score(y_true, y_pred)
        print(f'  {i+1}/{len(df_test)} done, 当前准确率: {acc:.4f}')

qlora_acc = accuracy_score(y_true, y_pred)
print(f'\nQLoRA 微调后准确率: {qlora_acc:.4f}')
print(classification_report(y_true, y_pred, zero_division=0))

# 保存结果
with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump({
        'accuracy': qlora_acc,
        'train_time_minutes': train_time / 60,
        'train_samples': len(df_train),
        'test_samples': len(df_test),
        'y_true': y_true,
        'y_pred': y_pred,
    }, f, ensure_ascii=False, indent=2)

print(f'\n结果已保存到: {OUTPUT_DIR}/results.json')
print('全部完成!')
