import argparse
import sys
import os
import torch
import torch.nn as nn
import yaml

from tokenizers import Tokenizer
from util import load_model


def calculate_surprisal(model, corpus):
    config = os.path.join(model, "config.yml")
    with open(config, "r") as f:
        config = yaml.safe_load(f)

    seq_len = config["training"]["sequence_length"]
    stride = seq_len // 2  # The window slides by half the sequence length
    assert config["use_bpe"], "surprisal script assumes BPE is used"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load BPE Tokenizer from JSON
    tokenizer_path = config["tokenizer_path"]
    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    
    # Get special token IDs
    bos_idx = tokenizer.token_to_id("<BOS>")
    print("bos idx:", bos_idx, file=sys.stderr)
        
    model = load_model(model, vocab_size)

    criterion = nn.CrossEntropyLoss(reduction='none')

    def process_article(text_chunk):
        if not text_chunk.strip():
            return

        encoding = tokenizer.encode(text_chunk)
        token_ids = encoding.ids
        tokens = encoding.tokens
            
        # Input sequence starts with BOS, target sequence is the actual tokens
        inputs = [bos_idx] + token_ids[:-1]
        targets = token_ids
        
        # Slide the window across the article
        for start_idx in range(0, len(inputs), stride):
            end_idx = min(start_idx + seq_len, len(inputs))
            
            win_inputs = inputs[start_idx:end_idx]
            win_targets = targets[start_idx:end_idx]
            
            input_tensor = torch.tensor([win_inputs], device=device)
            target_tensor = torch.tensor(win_targets, device=device)
            
            logits, _, _ = model(input_tensor) 
            logits = logits.squeeze(0) # Shape: [window_len, vocab_size]
            
            losses = criterion(logits, target_tensor)
            
            # For the first window, score everything (0 to seq_len)
            # For all subsequent windows, only score the second half
            score_start_in_window = 0 if start_idx == 0 else stride
            
            for j in range(score_start_in_window, len(win_targets)):
                global_idx = start_idx + j
                token_str = tokens[global_idx].replace("Ġ", "")
                val = losses[j].item()
                
                print(f"{token_str} {val:.6f}")
                
            if end_idx == len(inputs):
                break

    print("word totsurp")
    
    with torch.no_grad():
        with open(corpus, 'r') as f:
            article_text = ""
            
            for line in f:
                stripped_line = line.strip()
                if not stripped_line: 
                    continue
                
                if stripped_line == "!ARTICLE":
                    process_article(article_text.strip())
                    print("--- Article Boundary ---", file=sys.stderr)
                    article_text = ""
                    continue

                # Accumulate raw text, preserving necessary spacing for BPE
                article_text += stripped_line + " "
            
            # Process the final article if the file doesn't end with !ARTICLE
            process_article(article_text.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="model directory")
    parser.add_argument("corpus", help="corpus on which to calculate surprisal")
    args = parser.parse_args()
    calculate_surprisal(args.model, args.corpus)
