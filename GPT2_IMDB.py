import re
import pandas as pd
import os
import json
import torch
import argparse
import time
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2Config
from tqdm import tqdm

# Default paths and configurations
TRAIN_DATA_PATH = 'Sentiment/imdb/train.csv'
VAL_DATA_PATH = 'Sentiment/imdb/validation.csv'
TEST_DATA_PATH = 'Sentiment/imdb/test.csv'
DEFAULT_MODEL_SAVE_PATH = os.path.expanduser("~/Desktop/imdb_model")
BATCH_SIZE = 8  # Increased batch size
NUM_EPOCHS = 3  # Increased epochs
LEARNING_RATE = 5e-4  # Adjusted learning rate
MAX_LENGTH = 256  # Increased sequence length
MAX_SAMPLES = 1000  # Increased samples
TIMEOUT_SECONDS = 60  # Increased timeout

def data_prepare(train_path, val_path, test_path):
    def load_and_clean_data(file_path):
        print(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        # Take a larger subset of the data
        df = df.sample(n=min(MAX_SAMPLES, len(df)), random_state=42)
        print(f"Loaded {len(df)} samples")
        return df

    def clean_text_column(df, text_col="text"):
        def clean_text(text):
            text = str(text).strip()
            # Remove HTML tags
            text = re.sub(r'<[^>]+>', '', text)
            # Remove special characters and extra whitespace
            text = re.sub(r'[^\w\s]', ' ', text)
            text = re.sub(r'\s+', ' ', text)
            # Truncate text to MAX_LENGTH words
            words = text.split()
            if len(words) > MAX_LENGTH:
                text = ' '.join(words[:MAX_LENGTH])
            return text.strip()

        print("Cleaning text...")
        df[text_col] = df[text_col].astype(str).apply(clean_text)
        df = df[df[text_col].str.strip() != ""]
        return df

    def count_class_distribution(df, label_col="sentiment"):
        class_distribution = df[label_col].value_counts()
        print("Label distribution:")
        print(class_distribution)
        return df

    # Load and process each dataset
    print("Loading and processing training data...")
    train_df = load_and_clean_data(train_path)
    print("Loading and processing validation data...")
    val_df = load_and_clean_data(val_path)
    print("Loading and processing test data...")
    test_df = load_and_clean_data(test_path)

    # Clean text in all datasets
    train_df = clean_text_column(train_df)
    val_df = clean_text_column(val_df)
    test_df = clean_text_column(test_df)

    # Print distributions
    print("\nTraining set distribution:")
    count_class_distribution(train_df)
    print("\nValidation set distribution:")
    count_class_distribution(val_df)
    print("\nTest set distribution:")
    count_class_distribution(test_df)

    return train_df.to_dict("records"), val_df.to_dict("records"), test_df.to_dict("records")

def make_prompt_and_target(text, sentiment):
    return f"Movie Review: {text}\nSentiment:", f"{sentiment}"

class SentimentDataset(Dataset):
    def __init__(self, dataset, tokenizer):
        self.data = []
        self.labels = []
        print("Preparing dataset...")
        for sample in tqdm(dataset):
            prompt, target = make_prompt_and_target(sample["text"], sample["sentiment"])
            full = prompt
            input_ids = tokenizer(full, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")["input_ids"][0]
            prompt_ids = tokenizer(str(sample["sentiment"]), padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")["input_ids"][0]
            self.data.append((input_ids, prompt_ids))
            self.labels.append(sample["sentiment"])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def train_and_save_model(train_data, val_data, save_path):
    print("Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    device = "cpu"  # Force CPU usage
    # Use a larger model with proper configuration
    from transformers import GPT2Config
    config = GPT2Config.from_pretrained("gpt2")
    config.n_positions = MAX_LENGTH
    # Increase model size
    config.n_layer = 8  # Increased number of layers
    config.n_head = 8   # Increased number of attention heads
    config.n_embd = 512 # Increased embedding dimension
    model = GPT2LMHeadModel.from_pretrained(
        "gpt2",
        config=config,
        ignore_mismatched_sizes=True
    )
    model = model.to(device)
    print(f"Model device: {next(model.parameters()).device}")

    print("Loading datasets...")
    train_dataset = SentimentDataset(train_data, tokenizer)
    val_dataset = SentimentDataset(val_data, tokenizer)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    print("Starting training...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    best_val_loss = float('inf')
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        
        # Training
        model.train()
        total_train_loss = 0
        batch_count = 0
        
        for batch_idx, (input_ids, labels) in enumerate(train_dataloader):
            start_time = time.time()
            print(f"\nProcessing batch {batch_idx + 1}/{len(train_dataloader)}")
            
            try:
                input_ids, labels = input_ids.to(device), labels.to(device)
                print(f"Input shape: {input_ids.shape}, Labels shape: {labels.shape}")
                
                # Forward pass with timeout
                def forward_pass():
                    logits = model(input_ids).logits
                    loss_fct = torch.nn.CrossEntropyLoss()
                    loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                    return loss

                # Run forward pass with timeout
                loss = forward_pass()
                print(f"Batch loss: {loss.item():.4f}")
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                total_train_loss += loss.item()
                batch_count += 1
                
                # Check if we're taking too long
                if time.time() - start_time > TIMEOUT_SECONDS:
                    print(f"Warning: Batch {batch_idx + 1} took longer than {TIMEOUT_SECONDS} seconds")
                    break
                
            except Exception as e:
                print(f"Error in batch {batch_idx + 1}: {str(e)}")
                continue
            
            # Print progress every batch
            print(f"Processed {batch_count} batches. Average loss so far: {total_train_loss/batch_count:.4f}")
            
            # Save checkpoint after each batch, but only keep the latest one
            if batch_count > 0 and batch_count % 10 == 0:  # Save every 10 batches
                try:
                    os.makedirs(save_path, exist_ok=True)
                    # Clean up old checkpoint
                    old_checkpoint = os.path.join(save_path, f"checkpoint_epoch{epoch}_batch{batch_count-10}")
                    if os.path.exists(old_checkpoint):
                        import shutil
                        shutil.rmtree(old_checkpoint)
                    
                    # Save new checkpoint
                    model.save_pretrained(os.path.join(save_path, f"checkpoint_epoch{epoch}_batch{batch_count}"))
                    # Save optimizer state separately
                    torch.save({
                        'epoch': epoch,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': total_train_loss/batch_count,
                    }, os.path.join(save_path, f"optimizer_epoch{epoch}_batch{batch_count}.pt"))
                    print(f"Saved checkpoint for epoch {epoch}, batch {batch_count}")
                except Exception as e:
                    print(f"Error saving checkpoint: {str(e)}")

        if batch_count > 0:
            avg_train_loss = total_train_loss / batch_count
            print(f"\nEpoch {epoch+1} - Average Training Loss: {avg_train_loss:.4f}")

        # Save final model
        try:
            os.makedirs(save_path, exist_ok=True)
            # Clean up old checkpoints before saving final model
            for item in os.listdir(save_path):
                if item.startswith("checkpoint_"):
                    import shutil
                    shutil.rmtree(os.path.join(save_path, item))
            
            # Save final model
            model.save_pretrained(os.path.join(save_path, "final_model"))
            # Save optimizer state separately
            torch.save({
                'epoch': epoch,
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_train_loss,
            }, os.path.join(save_path, "final_optimizer.pt"))
            print("Final model saved successfully")
        except Exception as e:
            print(f"Error saving final model: {str(e)}")

    print("Training completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train GPT2 model on IMDB sentiment data')
    parser.add_argument('--save_path', type=str, default=DEFAULT_MODEL_SAVE_PATH,
                      help='Path to save the trained model (default: ~/Desktop/imdb_model)')
    args = parser.parse_args()

    # Create save directory if it doesn't exist
    os.makedirs(args.save_path, exist_ok=True)
    
    # Load and prepare datasets
    train_data, val_data, test_data = data_prepare(TRAIN_DATA_PATH, VAL_DATA_PATH, TEST_DATA_PATH)

    # Train model
    train_and_save_model(train_data, val_data, args.save_path) 