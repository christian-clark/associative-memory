import argparse
import os
import pickle
import time
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from torch.utils.data import DataLoader

from datasets import BPEWikiTextDataset, WordWikiTextDataset
from util import evaluate, load_model, logprint, set_seed


def train(config, model_path):
    bpe = config["use_bpe"]
    train_corpus = config["train_path"]
    valid_corpus = config["valid_path"]

    batch_size = config["training"]["batch_size"]
    seq_len = config["training"]["sequence_length"]
    epochs = config["training"]["epochs"]
    learning_rate = config["training"]["learning_rate"]
    seed = config["training"]["seed"]

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logprint(f"Training on: {device}")

    logprint("loading training corpus...")
    if bpe:
        logprint("using bpe for train corpus")
        tokenizer_path = config["tokenizer_path"]
        dataset = BPEWikiTextDataset(
            train_corpus, tokenizer_path, seq_len=seq_len
        )
    else:
        dataset = WordWikiTextDataset(
            train_corpus, seq_len=seq_len, max_vocab=config["model"]["max_vocab"]
        )
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    logprint("Loaded training corpus.")

    if valid_corpus:
        logprint("Loading validation corpus...")
        if bpe:
            logprint("using bpe for valid corpus")
            tokenizer_path = config["tokenizer_path"]
            val_dataset = BPEWikiTextDataset(
                valid_corpus, tokenizer_path, seq_len=seq_len
            )
        else:
            val_dataset = WordWikiTextDataset(
                valid_corpus, seq_len=seq_len, vocab=dataset.vocab
            )
        val_dataloader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        logprint("Loaded validation corpus.")
    else:
        val_dataset = None
        val_dataloader = None
    
    if bpe:
        vocab_size = dataset.vocab_size
    else:
        vocab_size = len(dataset.vocab)
    logprint("Vocab size:", vocab_size)
    logprint("Initializing model...")

    model = load_model(model_path, vocab_size, config=config, 
                       load_state_dict=False)
    logprint("Model initialized.")

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate) # AdamW is better for Transformers
    criterion = nn.CrossEntropyLoss()

    # --- Early Stopping Tracking ---
    best_val_loss = float('inf')
    patience = 3
    epochs_no_improve = 0

    logprint("Saving vocab and config...")
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    if not bpe:
        vocab_fn = config["training"]["vocab_fn"]
        vocab_path = os.path.join(model_path, vocab_fn)
        with open(vocab_path, "wb") as f:
            pickle.dump(dataset.vocab, f)
    config_fn = config["training"]["config_fn"]
    config_path = os.path.join(model_path, config_fn)
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    logprint("Saved vocab and config.")
    
    logprint("Training model...")
    model.train()
    for epoch in range(epochs):
        start_time = time.time()
        total_loss = 0
        
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # Forward: returns (logits, hidden_list)
            # ignore hidden_list for stateless training
            logits, _, _ = model(x)
            
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            
            # Clipping is still essential for recurrent stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 50 == 0 and batch_idx > 0:
                logprint(f"Epoch {epoch+1} | Batch {batch_idx} | Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / len(dataloader)
        # validation pass
        if val_dataset is not None:
            val_loss, val_perplexity = evaluate(model, val_dataloader, criterion, device, vocab_size)
            
            epoch_time = time.time() - start_time
            logprint(f"\n=== Epoch {epoch+1} Summary ({epoch_time:.1f}s) ===")
            logprint(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {val_perplexity:.2f}")
            
            # --- Checkpointing & Early Stopping ---
            if val_loss < best_val_loss:
                print(f"** Validation Loss improved from {best_val_loss:.4f} to {val_loss:.4f}. Saving model... **")
                best_val_loss = val_loss
                epochs_no_improve = 0

                best_weights_fn = config["training"]["best_weights_fn"]
                weights_path = os.path.join(model_path, best_weights_fn)
                torch.save(model.state_dict(), weights_path)

            else:
                epochs_no_improve += 1
                logprint(f"Validation loss did not improve. Patience: {epochs_no_improve}/{patience}")
                if epochs_no_improve >= patience:
                    logprint("\nEarly stopping triggered! Training halted.")
                    break 
            print("=======================================\n")
        else:
            logprint(f"=== Epoch {epoch+1} Finished | Avg Loss: {avg_train_loss:.4f} | Time: {time.time()-start_time:.2f}s ===")

    # --- Save ---
    logprint("Saving final model weights...")
    final_weights_fn = config["training"]["final_weights_fn"]
    weights_path = os.path.join(model_path, final_weights_fn)
    torch.save(model.state_dict(), weights_path)

    print("Training complete. Artifacts saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="configuration YAML file")
    parser.add_argument("model_path", help="output model directory")
    args = parser.parse_args()
    config = args.config
    # Load the YAML file
    with open(config, "r") as f:
        config = yaml.safe_load(f)
    train(config, args.model_path)
