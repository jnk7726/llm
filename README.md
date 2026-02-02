# Causal Decoder-Only Transformer based LLM from Scratch
Pico-LLM Project for CSCI-GA.2565 Machine Learning

![transformer](https://github.com/user-attachments/assets/c25eaff2-094e-42ec-865c-3fc27e46a551)


Datasets

- TinyStories: https://huggingface.co/datasets/roneneldan/TinyStories
- Cooking Knowledge Q\&A: https://huggingface.co/datasets/ktiyab/cooking-knowledge-basics

A comprehensive implementation of multiple language model architectures trained from scratch on storytelling and question-answering tasks.

## Project Overview

This project implements and trains multiple neural language models to explore different approaches to sequence modeling and text generation. We trained various architectures on the TinyStories dataset and a custom cooking basics dataset for question-answering tasks.

## Models Implemented

### 1. K-Gram MLP Sequential Model (`kgram_mlp_seq`)
A sliding window-based model that uses multi-layer perceptrons to predict the next token based on the previous k tokens.

**Architecture:**
- Sliding window of size k (default: 3)
- One-hot encoding of input tokens
- Multiple fully-connected layers with SiLU activation
- Configurable number of inner MLP layers
- Chunk-based processing to manage memory usage

**Key Features:**
- Efficient for smaller context windows
- Configurable embedding size (default: 1024)
- Memory-optimized with chunk processing

### 2. LSTM Sequential Model (`lstm_seq`)
A recurrent neural network-based approach using Long Short-Term Memory units for sequence modeling.

**Architecture:**
- Token embedding layer
- Single LSTM layer with configurable hidden size
- Output projection to vocabulary
- Maintains hidden states across sequence

**Key Features:**
- Handles variable-length sequences
- Better at capturing long-range dependencies than k-gram
- Configurable embedding and hidden sizes (default: 1024)

### 3. Causal Decoder-Only Transformer (`kvcache_transformer`)
A modern transformer architecture following the Llama3 design principles with attention mechanisms and positional encodings.

**Architecture:**
- **RMSNorm** (Root Mean Square Layer Normalization) instead of LayerNorm
- **Causal self-attention** with multiple heads (default: 8 heads)
- **SiLU activation** in feed-forward networks
- **Residual connections** throughout
- **Learned positional embeddings**
- Configurable number of transformer blocks (default: 6)

**Key Features:**
- State-of-the-art architecture based on Llama3
- Scaled dot-product attention with causal masking
- Feed-forward MLP with 4× hidden dimension expansion
- Proper weight initialization for stable training
- Model dimension: 512 (default)
- Supports sequences up to 2048 tokens

## Datasets

### TinyStories Dataset
- A dataset of simple, child-friendly stories
- Used for general language modeling and story generation
- Configurable sampling weight (default: 0.5)

### Cooking Basics Dataset
- Custom dataset for question-answering tasks
- Focus on cooking-related queries and instructions
- Enables domain-specific fine-tuning
- Configurable sampling weight (default: 0.0, can be enabled)

### Custom Text Files
- Support for additional custom text data sources
- Each line treated as a separate example
- Mixed with other datasets during training

## Training Features

- **Mixed Dataset Training:** Combine multiple data sources with configurable sampling probabilities
- **Weights & Biases Integration:** Track experiments, metrics, and model performance
- **Flexible Sequence Length:** Configurable block size (default: 1024 tokens)
- **Next-Token Prediction:** All models trained with cross-entropy loss
- **Text Generation:** Nucleus (top-p) sampling for diverse outputs
- **Checkpoint Saving:** Models saved at regular intervals
- **GPU Support:** CUDA acceleration with device selection
- **Batch Processing:** Configurable batch size and data loader workers
- **Torch Compile:** Optional torch.compile() for performance optimization

## Set up Python Environment

```bash
conda create -n pico-llm python=3.12.3
conda activate pico-llm
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install datasets tiktoken wandb
```

## Usage

### Training a Model

**Train LSTM model (default):**
```bash
python pico-llm.py --model_type lstm_seq --num_epochs 3 --batch_size 16 --learning_rate 1e-3
```

**Train Transformer model:**
```bash
python pico-llm.py --model_type kvcache_transformer --d_model 512 --n_heads 8 --n_blocks 6 --num_epochs 5
```

**Train K-Gram MLP model:**
```bash
python pico-llm.py --model_type kgram_mlp_seq --kgram_k 3 --num_epochs 3
```

**Train with cooking dataset for Q&A:**
```bash
python pico-llm.py --cooking_basics_weight 0.5 --tinystories_weight 0.5 --model_type lstm_seq
```

### Command-Line Arguments

**Model Selection:**
- `--model_type`: Choose from `kgram_mlp_seq`, `lstm_seq`, `kvcache_transformer`

**Training Hyperparameters:**
- `--num_epochs`: Number of training epochs (default: 3)
- `--batch_size`: Batch size (default: 16)
- `--learning_rate`: Learning rate (default: 1e-3)
- `--block_size`: Maximum sequence length (default: 1024)

**Model Architecture:**
- `--embed_size`: Embedding dimension for LSTM/MLP (default: 1024)
- `--d_model`: Transformer model dimension (default: 512)
- `--n_heads`: Number of attention heads (default: 8)
- `--n_blocks`: Number of transformer blocks (default: 6)
- `--mlp_hidden_dim`: MLP hidden dimension (default: 4 × d_model)

**Dataset Configuration:**
- `--tinystories_weight`: Probability of sampling TinyStories (default: 0.5)
- `--cooking_basics_weight`: Probability of sampling cooking dataset (default: 0.0)
- `--input_files`: Additional custom text files

**Logging & Monitoring:**
- `--use_wandb`: Enable Weights & Biases logging
- `--wandb_project`: W&B project name (default: "pico-llm")
- `--wandb_run_name`: W&B run name
- `--log_interval_steps`: Steps between metric logging (default: 100)
- `--sample_interval_seconds`: Seconds between text generation samples (default: 30)

**Generation:**
- `--prompt`: Text prompt for generation (default: "Once upon a")

**Performance:**
- `--device_id`: Device to use (default: "cuda:0")
- `--use_compile`: Enable torch.compile() for speed
- `--num_workers`: Data loader workers (default: 4)

## Text Generation

All models support text generation with nucleus sampling:
- Generates coherent continuations from prompts
- Top-p (nucleus) sampling for diversity
- Configurable generation length
- Real-time generation during training for monitoring

## Project Structure

```
pico-llm-ml/
├── pico-llm.py          # Main training script with all models
├── utils.py             # Utility functions (seeding, etc.)
├── eval.py              # Evaluation script
├── requirements.txt     # Python dependencies
├── 3seqs.txt           # Sample sequences
├── Pico_LLM_Presentation_PPT.pdf  # Project presentation
└── README.md           # This file
```

## Results

For detailed results, training curves, and model comparisons, please refer to the [presentation](Pico_LLM_Presentation_PPT.pdf).

## Key Implementation Details

- **Tokenization:** Uses GPT-2 tokenizer via tiktoken (vocab size: 50,257)
- **Loss Function:** Cross-entropy loss for next-token prediction
- **Optimization:** Adam optimizer with configurable learning rate
- **Data Loading:** Custom dataset with sequence padding and batching
- **Sequence Format:** (seq_len, batch_size) for efficient processing

## Authors

- **Jay Kaoshik**
- **Soham Chitnis**
