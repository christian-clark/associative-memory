import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


def train_bytelevel_bpe(input_corpus, output_json):
    # 1. Initialize BPE (No <unk> token needed for ByteLevel!)
    tokenizer = Tokenizer(BPE())
    
    # 2. Use ByteLevel pre-tokenizer and decoder
    # add_prefix_space=False means it won't force a space at the very beginning of the document
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    # 3. Configure Trainer
    # We must explicitly provide the ByteLevel alphabet (all 256 byte values)
    # so the model knows its base characters before merging.
    trainer = BpeTrainer(
        vocab_size=30000, 
        #special_tokens=["<BOS>", "<EOS>", "<unk>"],
        special_tokens=["<BOS>", "<EOS>"],
        initial_alphabet=ByteLevel.alphabet()
    )

    # 4. Train on your local files
    #files = ["inputs/wikitext-103-raw/detokenized/wiki.train.txt"]
    files = [input_corpus]
    print("Training Byte-Level BPE tokenizer...")
    tokenizer.train(files, trainer)

    # 5. Save
    tokenizer.save(output_json)
    print(f"Saved to {output_json}")


if __name__ == "__main__":
    input_corpus = sys.argv[1]
    output_json = sys.argv[2]
    train_bytelevel_bpe(input_corpus, output_json)