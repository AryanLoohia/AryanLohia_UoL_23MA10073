import os

# Set environment variables BEFORE importing datasets/transformers
os.environ['HF_DATASETS_CACHE'] = "D:/dataset_cache"
os.environ['TRANSFORMERS_CACHE'] = "D:/dataset_cache"

import json
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import GPT2Tokenizer
from transformer_lens import HookedTransformer, HookedTransformerConfig
import pandas as pd
# ---------------- Config ----------------
TRAIN_DATA_PATH = "yelp_polarity" # Or "stanfordnlp/imdb".Load from huggingface
MODEL_SAVE_PATH = "D:/transformerlens_yelp_model"
DATASET_CACHE_DIR = "D:/dataset_cache"  # Cache datasets on D drive
BATCH_SIZE = 20
NUM_EPOCHS = 3
LEARNING_RATE = 5e-4
MAX_LENGTH = 100
NUM_SAMPLE = 100  # Reduced from 1000 to save disk space
# ---------------- Utils ----------------
def make_prompt_and_target(text, label):
    return f"Review: {text}\nSentiment:", f"{label}"

class SentimentDataset(Dataset):
    def __init__(self, dataset, tokenizer):
        self.data = []
        self.labels = []
        for sample in dataset:
            #label = 1 if sample["label"] == "pos" else 0
            prompt, target = make_prompt_and_target(sample["text"], sample["label"])
            full = prompt 
            input_ids = tokenizer(full, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")["input_ids"][0]
            prompt_ids = tokenizer(str(sample["label"]), padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")["input_ids"][0]
            loss_mask = (prompt_ids == tokenizer.pad_token_id).long()
            self.data.append((input_ids, prompt_ids))
            self.labels.append(sample["label"])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def sanitize_for_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(i) for i in obj]
    if isinstance(obj, torch.dtype) or isinstance(obj, torch.device):
        return str(obj)
    return obj

def check_drive_accessibility(save_path):
    """Check if the save path is accessible and has enough space"""
    try:
        # Check if we can create the directory
        os.makedirs(save_path, exist_ok=True)
        
        # Try to write a small test file
        test_file = os.path.join(save_path, "test_write.tmp")
        with open(test_file, 'w') as f:
            f.write("test")
        
        # Clean up test file
        os.remove(test_file)
        
        print(f"✓ D drive is accessible and writable")
        return True
    except Exception as e:
        print(f"✗ Error accessing D drive: {e}")
        return False

def setup_dataset_cache():
    """Set up dataset caching on D drive"""
    try:
        # Create cache directory on D drive
        os.makedirs(DATASET_CACHE_DIR, exist_ok=True)
        
        # Set environment variables for datasets library
        os.environ['HF_DATASETS_CACHE'] = DATASET_CACHE_DIR
        os.environ['TRANSFORMERS_CACHE'] = DATASET_CACHE_DIR
        
        print(f"✓ Dataset cache directory created: {DATASET_CACHE_DIR}")
        print(f"✓ Environment variables set for caching on D drive")
        return True
    except Exception as e:
        print(f"✗ Error setting up dataset cache: {e}")
        return False

# ---------------- Training Function ----------------
def train_and_save_model(train_data_path, save_path):
    print("Checking D drive accessibility...")
    if not check_drive_accessibility(save_path):
        print("Cannot access D drive. Please check if it's mounted and has write permissions.")
        return
    
    print("Setting up dataset caching on D drive...")
    if not setup_dataset_cache():
        print("Warning: Could not set up dataset caching on D drive. Using default cache location.")
    
    print("Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = HookedTransformer.from_pretrained("gpt2-small", device="cuda:0" if torch.cuda.is_available() else "cpu")
    model.cfg.use_attn_in = True
    model.cfg.use_split_qkv_input = True
    model.cfg.use_attn_result = True
    model.cfg.use_hook_mlp_in = True

    device = model.cfg.device
    model.train()

    print("Loading dataset...")
    try:
        # Try to load a smaller subset to avoid disk space issues
        print(f"Loading {NUM_SAMPLE} samples from yelp_polarity dataset...")
        raw_data = load_dataset('yelp_polarity', split='train[:1000]')  # Load only first 1000 samples
        raw_data = raw_data.select(range(NUM_SAMPLE))  # Then select our desired number
        raw_data = raw_data.to_pandas().to_dict("records")
        print(f"Successfully loaded {len(raw_data)} samples")
    except OSError as e:
        if "Not enough disk space" in str(e):
            print("Disk space error detected. Trying with even smaller dataset...")
            try:
                # Try with an even smaller subset
                raw_data = load_dataset('yelp_polarity', split='train[:100]')
                raw_data = raw_data.select(range(min(NUM_SAMPLE, 50)))
                raw_data = raw_data.to_pandas().to_dict("records")
                print(f"Successfully loaded {len(raw_data)} samples with reduced size")
            except Exception as e2:
                print(f"Still getting disk space error: {e2}")
                print("Please free up some disk space or use a different dataset.")
                return
        else:
            print(f"Error loading dataset: {e}")
            return
    except Exception as e:
        print(f"Unexpected error loading dataset: {e}")
        return
    dataset = SentimentDataset(raw_data, tokenizer)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print("Starting training...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        for input_ids, label_id in dataloader:
            input_ids, label_id = input_ids.to(device), label_id.to(device)
            with torch.cuda.amp.autocast():
                logits = model(input_ids)
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                loss = loss_fct(logits.reshape(-1, logits.size(-1)), label_id.reshape(-1))
                final_loss = loss.sum() 

            optimizer.zero_grad()
            scaler.scale(final_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += final_loss.item()

        print(f"Epoch {epoch+1} completed. Avg Loss: {total_loss / len(dataloader):.4f}")

    print(f"Saving model to: {save_path}")
    try:
        os.makedirs(save_path, exist_ok=True)
        print(f"Created directory: {save_path}")
        
        # Save model state dict
        model_path = os.path.join(save_path, "model_state_dict.pth")
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to: {model_path}")
        
        # Save config
        config_dict = sanitize_for_json(model.cfg.to_dict())
        config_path = os.path.join(save_path, "config.json")
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=4)
        print(f"Config saved to: {config_path}")
        
        print("Training and saving completed successfully!")
        
    except Exception as e:
        print(f"Error saving model: {e}")
        print("Please check if D drive is accessible and has enough space.")
        return

# ---------------- Entry Point ----------------
if __name__ == "__main__":
    train_and_save_model(TRAIN_DATA_PATH, MODEL_SAVE_PATH)

# Load the model (this will download only the config and minimal weights)
model = HookedTransformer.from_pretrained("gpt2-small")

# Get the config from the model
config = model.cfg

# Save as JSON
import json, os
save_path = "D:/transformerlens_yelp_model"
os.makedirs(save_path, exist_ok=True)
config_path = os.path.join(save_path, "config.json")
with open(config_path, "w") as f:
    json.dump(config.to_dict(), f, indent=4)

print(f"Config saved to: {config_path}")
