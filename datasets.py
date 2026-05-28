import math
import numpy as np
import os
import random
import torch
import yaml

from collections import Counter
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from cbrrnn import CbrRnn
from cbrrnnm import CbrRnnM


class WordWikiTextDataset(Dataset):
    def __init__(self, file_path, seq_len=128, vocab=None, max_vocab=1000000):
        self.seq_len = seq_len
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Cannot find {file_path}. Ensure the file exists.")
            
        print(f"Loading local data from {file_path}...")
        
        # read and tokenize
        tokens = ["<BOS>"] # global start
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # WikiText marks new articles with headers like "= = Title = ="
                if line.startswith("=") and line.endswith("="):
                    tokens.append("<EOS>")
                    tokens.append("<BOS>")
                else:
                    # The text is already space-delimited
                    tokens.extend(line.split(' '))
                
        # build vocabulary (only on the training split)
        if vocab is None:
            print("Building vocabulary...")
            counts = Counter(tokens)
            # don't filter by frequency here because wikitext-103-v1 
            # already replaced rare words with '<unk>'
            vocab_list = ["<EOS>", "<BOS>", "<unk>"] + \
                         [w for w, c in counts.most_common(max_vocab) if w not in ["<EOS>", "<BOS>", "<unk>"]]
            self.vocab = {w: i for i, w in enumerate(vocab_list)}
        else:
            self.vocab = vocab
            
        print(f"Numericalizing {len(tokens)} tokens...")
        unk_idx = self.vocab.get("<unk>", 2)
        self.data = torch.tensor([self.vocab.get(w, unk_idx) for w in tokens], dtype=torch.long)
        
        self.num_sequences = (len(self.data) - 1) // seq_len
        print(f"Created {self.num_sequences} sequences of length {seq_len}.")

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y


class BPEWikiTextDataset(Dataset):
    def __init__(self, file_path, tokenizer_path, seq_len=128):
        self.seq_len = seq_len
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Cannot find {file_path}.")
            
        print(f"Loading BPE Tokenizer from {tokenizer_path}...")
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        # get special token ids
        bos_id = self.tokenizer.token_to_id("<BOS>")
        eos_id = self.tokenizer.token_to_id("<EOS>")
        
        print(f"Loading and encoding {file_path}...")
        
        # read the whole file and handle boundaries
        all_text = ""
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                
                # Replace article boundaries with a specific string we can split on later
                # or just inject the special tokens directly into the ID stream
                if line.startswith("=") and line.endswith("="):
                    all_text += " [ARTICLE_BOUNDARY] "
                else:
                    all_text += line + " "

        # encode everything at once (Rust makes this incredibly fast)
        encoded = self.tokenizer.encode(all_text)
        raw_ids = encoded.ids
        
        # inject bos/eos at the boundaries
        # manually process the IDs to swap boundary marker for <EOS><BOS>
        boundary_id = self.tokenizer.token_to_id("[ARTICLE_BOUNDARY]") 
        
        final_ids = [bos_id]
        for token_id in raw_ids:
            if token_id == boundary_id:
                final_ids.extend([eos_id, bos_id])
            else:
                final_ids.append(token_id)
                
        self.vocab_size = self.tokenizer.get_vocab_size()
        
        # convert to tensor and chunk
        self.data = torch.tensor(final_ids, dtype=torch.long)
        self.num_sequences = (len(self.data) - 1) // seq_len
        print(f"Created {self.num_sequences} sequences. Vocab Size: {self.vocab_size}")

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y
