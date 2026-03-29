# GPT-2 in C++

A minimalist, from-scratch implementation of GPT-2 inference in pure C++ using the Eigen library. It reads Hugging Face `.safetensors` directly without relying on any deep learning frameworks.

## Prerequisites
- `g++` (with C++17 support) and `make`
- `curl` and `wget` (for auto-downloading dependencies)
- Python 3 with `tiktoken` (for BPE tokenization)

## Usage

### 1. Build the Project
Run `make` to compile the project. The script will automatically download the required header-only C++ libraries (Eigen 3.4.0 and nlohmann/json) into `lib/` and build the executable.
```bash
make
```

### 2. Download Weights
Download the official GPT-2 (124M) `model.safetensors` (~522MB) from Hugging Face:
```bash
make gpt2-weights
```

### 3. Install Python Tokenizer
The project uses a lightweight Python helper for encoding and decoding text. Make sure you install the required package in your Python environment:
```bash
pip install tiktoken
```

### 4. Run Inference
Execute the compiled binary to start text generation:
```bash
./bin/main
```
