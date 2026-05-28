import argparse
import sys
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer, GPT2Model, GPT2TokenizerFast


parser = argparse.ArgumentParser()
parser.add_argument("llm", choices=["gpt2", "opt"])
parser.add_argument("mode", choices=["avg", "layer", "head"])
parser.add_argument("corpus")
parser.add_argument("--layer", type=int, default=None)
parser.add_argument("--head", type=int, default=None)
args = parser.parse_args()

mode = args.mode
assert mode in ["avg", "layer", "head"]
if mode in ["layer", "head"]:
    assert args.layer is not None, "layer index must be specified for 'layer' or 'head' modes"
if mode in ["head"]:
    assert args.head is not None, "head index must be specified for 'head' mode"

llm = args.llm
assert llm in ["gpt2", "opt"]

# load model and tokenizer
if llm == "gpt2":
    model = GPT2Model.from_pretrained(llm)
    tokenizer = GPT2TokenizerFast.from_pretrained(llm)
else:
    model_name = "facebook/opt-125m"
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)


cache_K = {}
cache_V = {}

# hooks for gpt2
def get_kv_hook(layer_idx):
    def hook(module, input, output):
        n_embd = model.config.n_embd
        # c_attn outputs Q, K, V concatenated along the last dimension
        cache_K[layer_idx] = output[:, :, n_embd:2*n_embd]
        cache_V[layer_idx] = output[:, :, 2*n_embd:]
    return hook

# hooks for opt
def get_k_hook(layer_idx):
    def hook(module, input, output):
        # output shape: [batch_size, seq_len, hidden_size]
        cache_K[layer_idx] = output
    return hook

# hooks for opt
def get_v_hook(layer_idx):
    def hook(module, input, output):
        # output shape: [batch_size, seq_len, hidden_size]
        cache_V[layer_idx] = output
    return hook

handles = []

if llm == "gpt2":
    hidden_layer_count = model.config.n_layer
    for i in range(hidden_layer_count):
        handles.append(model.h[i].attn.c_attn.register_forward_hook(get_kv_hook(i)))
else:
    hidden_layer_count = model.config.num_hidden_layers
    for i in range(hidden_layer_count):
        layer = model.decoder.layers[i]
        handles.append(layer.self_attn.k_proj.register_forward_hook(get_k_hook(i)))
        handles.append(layer.self_attn.v_proj.register_forward_hook(get_v_hook(i)))

# windowing parameters
MAX_LEN = 1024
STRIDE = 512 # window i+1 overlaps with the latter half of window i

corpus = open(args.corpus).read()

passages = [p.strip() for p in corpus.split('!ARTICLE') if p.strip()]

n_layers = model.config.n_layer if llm == "gpt2" else model.config.num_hidden_layers
n_heads = model.config.n_head if llm == "gpt2" else model.config.num_attention_heads
if mode == "avg":
    print("word update rolled")
elif mode == "layer":
    header = ["word"] + [f"L{i}update" for i in range(n_layers)] + ["rolled"]
    print(" ".join(header))
else:
    header = ["word"] + [f"L{l}H{h}update" for l in range(n_layers) for h in range(n_heads)] + ["rolled"]
    print(" ".join(header))

for passage in passages:
    print("new passage", file=sys.stderr)
    encoding = tokenizer(passage, return_offsets_mapping=True)
    input_ids = encoding['input_ids']
    word_ids = encoding.word_ids()

    seq_len = len(input_ids)

    if mode == "avg":
        # array to store the final raw update score for every token in the passage
        global_token_scores = np.zeros(seq_len)
    elif mode == "layer":
        # Shape: (seq_len, n_layers)
        global_token_scores = np.zeros((seq_len, n_layers))
    else: # per-head
        # Shape: (seq_len, 144)
        global_token_scores = np.zeros((seq_len, n_layers * n_heads))

    # process sliding windows
    for begin_loc in range(0, seq_len, STRIDE):
        end_loc = min(begin_loc + MAX_LEN, seq_len)
        window_ids = input_ids[begin_loc:end_loc]

        if len(window_ids) == 0:
            break

        with torch.no_grad():
            inputs_tensor = torch.tensor([window_ids], device=model.device)
            outputs = model(inputs_tensor)

        window_len = len(window_ids)

        if llm == "gpt2":
            n_heads = model.config.n_head
            hidden_size = model.config.n_embd
        else:
            n_heads = model.config.num_attention_heads
            hidden_size = model.config.hidden_size
        head_dim = hidden_size // n_heads

        all_layers_raw_norm = []

        for layer_idx in range(hidden_layer_count):
            K = cache_K[layer_idx]
            V = cache_V[layer_idx]

            K_heads = K.view(1, window_len, n_heads, head_dim).transpose(1, 2)
            V_heads = V.view(1, window_len, n_heads, head_dim).transpose(1, 2)

            # K * K^T
            scores = torch.matmul(K_heads, K_heads.transpose(-1, -2))
            
            # scale by 1/sqrt(d) for stability
            scores = scores / (head_dim ** 0.5)

            # strict causal mask (j < i)
            mask = torch.ones(window_len, window_len, dtype=torch.bool, device=model.device)
            mask = mask.triu(diagonal=0)
            scores.masked_fill_(mask, float('-inf'))

            attn_weights = torch.nn.functional.softmax(scores, dim=-1)
            # convert NaNs to 0 (first token has no past, resulting in NaN)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

            # predict v based on past key similarities
            predicted_V_heads = torch.matmul(attn_weights, V_heads)

            # calculate gap between current prediction of v and actual v
            # Shape: [1, n_heads, window_len, head_dim]
            gap_heads = V_heads - predicted_V_heads

            # calculate L2 norms for delta-V and K
            # shape of both: [1, n_heads, window_len]
            gap_norm_heads = torch.norm(gap_heads, dim=-1)
            k_norm_heads = torch.norm(K_heads, dim=-1)

            # frobenius norm of the rank-1 update matrix per head
            # formula: ||u v^T||_F = ||u||_2 * ||v||_2
            head_update_norms = gap_norm_heads * k_norm_heads

            if mode == "head":
                # squeeze out the batch dimension to leave [n_heads, window_len]
                all_layers_raw_norm.append(head_update_norms.squeeze(0))
            else: # avg or layer-wise
                # mean over the n_heads dimension (dim=1) -> Shape: [1, window_len]
                avg_update_norm = torch.mean(head_update_norms, dim=1)
                all_layers_raw_norm.append(avg_update_norm)

        if mode == "avg":
            # average across layers -> shape [1, window_len]
            average_raw_norm = torch.stack(all_layers_raw_norm).mean(dim=0).squeeze(0).cpu().numpy()

            # first token of any sequence context has no past, set to 0
            average_raw_norm[0] = 0.0

            # decide which token scores to "keep" from this window.
            # if it's the first window, keep everything.
            # otherwise, only keep the scores for the new tokens (index >= STRIDE in the window).
            if begin_loc == 0:
                global_token_scores[begin_loc:end_loc] = average_raw_norm[:]
            else:
                # the tokens from STRIDE to the end of the window are the new ones conditioned on the overlap
                keep_start_idx = STRIDE
                if keep_start_idx < window_len: # Ensure we don't index out of bounds on the final small window
                    global_token_scores[begin_loc + keep_start_idx : end_loc] = average_raw_norm[keep_start_idx:]

        elif mode == "layer":
            # stack into [n_layers, 1, window_len], drop batch dim, transpose to [window_len, n_layers]
            layer_norms = torch.stack(all_layers_raw_norm).squeeze(1).transpose(0, 1).cpu().numpy()

            # first token of any sequence context has no past, set to 0 strictly across all layers.
            layer_norms[0, :] = 0.0

            # decide which token scores to "keep" from this window.
            if begin_loc == 0:
                global_token_scores[begin_loc:end_loc] = layer_norms[:]
            else:
                # the tokens from STRIDE to the end of the window are the new ones conditioned on the overlap
                keep_start_idx = STRIDE
                if keep_start_idx < window_len: # Ensure we don't index out of bounds on the final small window
                    global_token_scores[begin_loc + keep_start_idx : end_loc] = layer_norms[keep_start_idx:]

        else:
            # stack into [n_layers, n_heads, window_len]
            # flatten the first two dims -> [144, window_len]
            # transpose for storage -> [window_len, 144]
            layer_head_norms = torch.stack(all_layers_raw_norm).view(-1, window_len).transpose(0, 1).cpu().numpy()

            # First token of any sequence context has no past, set to 0
            layer_head_norms[0, :] = 0.0

            if begin_loc == 0:
                global_token_scores[begin_loc:end_loc] = layer_head_norms[:]
            else:
                keep_start_idx = STRIDE
                if keep_start_idx < window_len:
                    global_token_scores[begin_loc + keep_start_idx : end_loc] = layer_head_norms[keep_start_idx:]

    # aggregate subword tokens into original words
    # group token scores by their word_id
    word_scores = {}

    for token_idx, word_id in enumerate(word_ids):
        if word_id is None: # special tokens (like spaces/punctuation depending on tokenizer config)
            continue

        if word_id not in word_scores:
            word_scores[word_id] = []
        word_scores[word_id].append(global_token_scores[token_idx])

    # format and print the output
    for word_id, scores in word_scores.items():
        start_char, end_char = encoding.word_to_chars(word_id)
        word_text = passage[start_char:end_char].strip()

        if not word_text:
            continue
        rolled = 1 if len(scores) > 1 else 0

        if mode == "avg":
            avg_update = np.mean(scores)
            print(word_text, avg_update, rolled)
        elif mode == "layer":
            # average across the subwords. axis=0 computes the mean column-wise (per layer)
            avg_update_per_layer = np.mean(scores, axis=0)
            layer_strs = " ".join([f"{val:.5f}" for val in avg_update_per_layer])
            print(f"{word_text} {layer_strs} {rolled}")
        else:
            # average across the subwords per column (axis=0)
            avg_update_per_feature = np.mean(scores, axis=0)
            feature_strs = " ".join([f"{val:.5f}" for val in avg_update_per_feature])
            print(f"{word_text} {feature_strs} {rolled}")

# clean up hooks
for h in handles:
    h.remove()
