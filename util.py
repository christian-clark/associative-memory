import math
import numpy as np
import os
import random
import torch
import yaml

from cbrrnn import CbrRnn
from cbrrnnm import CbrRnnM


def logprint(*args, **kwargs):
    print(*args, flush=True, **kwargs)


def set_seed(seed: int = 42):
    """Sets the seed for reproducible training."""
    # Set Python's built-in random seed
    random.seed(seed)
    
    # Set NumPy's random seed (often used by data processing libraries)
    np.random.seed(seed)
    
    # Set PyTorch's seed for CPU operations (affects weight initialization)
    torch.manual_seed(seed)
    
    # Set PyTorch's seed for GPU operations
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # For multi-GPU setups
        
    # Force deterministic algorithms for CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

def evaluate(model, dataloader, criterion, device, vocab_size):
    model.eval() # Switch to evaluation mode
    total_loss = 0.0
    total_batches = 0
    
    with torch.no_grad(): # Disable gradient computation
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits, _, _ = model(x)
            
            # Calculate loss
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            total_loss += loss.item()
            total_batches += 1
            
    avg_loss = total_loss / total_batches
    # Perplexity is e^(cross-entropy loss)
    perplexity = math.exp(avg_loss) if avg_loss < 50 else float('inf')
    
    model.train() # Switch back to training mode
    return avg_loss, perplexity
    

def load_model(model_dir, vocab_size, config=None, load_state_dict=True):
    if config is None:
        config = os.path.join(model_dir, "config.yml")
        with open(config, "r") as f:
            config = yaml.safe_load(f)
    model_class = config["class"]
    best_weights_fn = config["training"]["best_weights_fn"]
    seq_len = config["training"]["sequence_length"]
    model_path = os.path.join(model_dir, best_weights_fn)

    embed_dim = config["model"]["d_model"]
    d_qk = config["model"]["d_qk"]
    d_v = config["model"]["d_v"]
    d_hid = config["model"]["d_hid"]
    rope_base = config["model"]["rope_base"]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TODO continue here
    if model_class == "CbrRnn":
        model = CbrRnn(vocab_size, embed_dim, d_qk, d_v, d_hid, seq_len, rope_base )
    elif model_class == "CbrRnnM":
        update_weight = config["model"]["update_weight"]
        model = CbrRnnM(vocab_size, embed_dim, d_qk, d_v, d_hid, seq_len,
                         rope_base, update_weight)
    else:
        raise Exception("Model class not recognized")
    
    if load_state_dict:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    model.to(device)
    return model
