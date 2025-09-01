import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from transformers import TrainingArguments
print(TrainingArguments.__module__)


# Step 1: Load your dataset
df = pd.read_csv("mood_dataset_300.csv")
df = df[['text', 'label']]  # Ensure only needed columns
df = df.dropna()

# Step 2: Split the data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["text"].tolist(), df["label"].tolist(), test_size=0.2, random_state=42
)

# Step 3: Load tokenizer
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')

# Step 4: Tokenize the dataset
train_encodings = tokenizer(train_texts, truncation=True, padding=True)
test_encodings = tokenizer(test_texts, truncation=True, padding=True)

# Step 5: Convert to HuggingFace Dataset
train_dataset = Dataset.from_dict({
    'input_ids': train_encodings['input_ids'],
    'attention_mask': train_encodings['attention_mask'],
    'labels': train_labels
})

test_dataset = Dataset.from_dict({
    'input_ids': test_encodings['input_ids'],
    'attention_mask': test_encodings['attention_mask'],
    'labels': test_labels
})

# Step 6: Load BERT model
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)

# Step 7: Define training arguments
training_args = TrainingArguments(
    output_dir='./bert_mood_model',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    evaluation_strategy="epoch"
)


# Step 8: Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Step 9: Train the model
trainer.train()

# Step 10: Save model and tokenizer
model.save_pretrained("mood_bert_model")
tokenizer.save_pretrained("mood_bert_model")
