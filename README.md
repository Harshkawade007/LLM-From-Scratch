# Fine-Tuned LLM Evaluation

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformer%20from%20scratch-ee4c2c)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Project](https://img.shields.io/badge/LLM-Fine--Tuning%20%26%20Evaluation-green)

This repository contains an end-to-end learning project that walks through how a GPT-style language model is prepared, built, trained, fine-tuned, and evaluated.

The main notebook is:

[`Fine_tuned_LLM_Evaluation_final.ipynb`](Fine_tuned_LLM_Evaluation_final.ipynb)

The notebook is intentionally written as a full learning journey. It begins with text preprocessing and tokenization, then builds transformer components from scratch, assembles a GPT-style model, loads pretrained GPT-2 weights, fine-tunes the model for downstream tasks, and finally evaluates both classification and instruction-following behavior.

This README is a detailed companion guide. It is meant to explain the notebook without requiring someone to read every code cell first.

## Project Roadmap

```mermaid
flowchart TD
    A["Raw text"] --> B["Tokenization"]
    B --> C["Token IDs"]
    C --> D["Input-target pairs"]
    D --> E["Token and positional embeddings"]
    E --> F["Attention mechanisms"]
    F --> G["Transformer block"]
    G --> H["GPT-style model"]
    H --> I["Training and generation"]
    I --> J["Pretrained GPT-2 weights"]
    J --> K["Classification fine-tuning"]
    J --> L["Instruction fine-tuning"]
    K --> M["Accuracy evaluation"]
    L --> N["LLM-as-a-judge evaluation"]
```

## What This Project Covers

| Stage | Main Idea |
| --- | --- |
| Text preprocessing | Convert raw text into clean token sequences |
| Tokenization | Map text into token IDs that a model can process |
| Embeddings | Convert token IDs into learnable vector representations |
| Attention | Let each token decide which previous tokens are most relevant |
| GPT architecture | Build a decoder-only transformer for next-token prediction |
| Training | Optimize the model using cross-entropy loss |
| Decoding | Generate text using greedy decoding, temperature, and top-k sampling |
| Pretrained weights | Load GPT-2 weights into the custom implementation |
| Classification fine-tuning | Adapt GPT for spam/not-spam classification |
| Instruction fine-tuning | Train GPT-2 medium on instruction-response data |
| Evaluation | Use accuracy for classification and LLM judging for open-ended responses |

## 1. Text Preprocessing and Tokenization

The notebook starts with a small text corpus, *The Verdict*, and uses it to introduce the basic data pipeline for language models.

Raw text cannot be passed directly into a neural network. A model only understands numbers, so the first task is to split text into smaller units and map those units to integer IDs.

The first tokenizer is built manually. It uses regular expressions to split text into:

- words
- punctuation marks
- whitespace-separated tokens
- special symbols

This simple tokenizer helps explain the basic idea clearly:

```text
raw text -> tokens -> token IDs
```

Example:

```text
"Hello, world!" -> ["Hello", ",", "world", "!"] -> [113, 5, 267, 6]
```

The notebook then builds a vocabulary by collecting all unique tokens from the text and assigning each token an integer ID.

## 2. Vocabulary and Special Tokens

A vocabulary is a lookup table that maps tokens to IDs.

```text
"the"   -> 742
"book"  -> 1031
"."     -> 7
```

The notebook also creates an inverse vocabulary so IDs can be converted back into text.

```text
742  -> "the"
1031 -> "book"
7    -> "."
```

The first tokenizer works only for words that already exist in the vocabulary. If it sees a new word, it fails. To fix that, the notebook adds special tokens:

| Token | Purpose |
| --- | --- |
| `<|unk|>` | Represents unknown words |
| `<|endoftext|>` | Separates documents or independent text segments |

This is an important concept because real language models need to handle text that was not seen exactly during training.

## 3. Byte Pair Encoding

After the simple tokenizer, the notebook introduces Byte Pair Encoding using the GPT-2 tokenizer from `tiktoken`.

Simple word-level tokenization has a major limitation: the vocabulary can become extremely large, and unknown words are difficult to handle.

BPE solves this by splitting rare words into smaller subword units.

For example, instead of needing a full token for every possible word, BPE can represent unusual words using smaller pieces:

```text
unfamiliarword -> ["un", "familiar", "word"]
```

This gives the tokenizer two useful properties:

- common words can stay as single tokens
- rare or unknown words can be decomposed into subword tokens

The notebook uses the GPT-2 BPE tokenizer because GPT-style models are trained on token IDs produced by this kind of tokenizer.

## 4. Creating Input-Target Pairs

GPT models are trained with next-token prediction.

The model receives a sequence of tokens and learns to predict the next token at each position.

```text
input : [The, cat, sat]
target: [cat, sat, down]
```

The notebook creates these examples using a sliding window over the tokenized text.

```mermaid
flowchart LR
    A["Full token sequence"] --> B["Window 1"]
    A --> C["Window 2"]
    A --> D["Window 3"]
    B --> E["Input-target pair"]
    C --> F["Input-target pair"]
    D --> G["Input-target pair"]
```

The `Dataset` stores individual input-target pairs. The `DataLoader` groups them into batches, optionally shuffles them, and feeds them to the model during training.

This section is the bridge between raw text and model training.

## 5. Token Embeddings

Token IDs are just integer labels. They do not contain meaning by themselves.

For example:

```text
cat -> 10
dog -> 827
car -> 219
```

The numbers do not tell the model that `cat` and `dog` are more related than `cat` and `car`.

Embeddings solve this problem by mapping each token ID to a learnable vector.

```text
token ID -> embedding vector
10       -> [0.12, -0.31, 0.44, ...]
```

During training, the model adjusts these vectors so tokens used in similar contexts can develop useful internal representations.

## 6. Positional Embeddings

Transformers process many tokens in parallel. Because of that, they do not automatically know the order of tokens.

The sentence:

```text
The dog chased the cat.
```

has a different meaning from:

```text
The cat chased the dog.
```

The words are similar, but the positions change the meaning.

The notebook adds positional embeddings to token embeddings:

```mermaid
flowchart TD
    A["Token ID"] --> B["Token embedding"]
    C["Position index"] --> D["Positional embedding"]
    B --> E["Input embedding"]
    D --> E
```

The final input representation is:

```text
input embedding = token embedding + positional embedding
```

This gives the model both semantic information and word-order information.

## 7. Simplified Attention

Attention is the mechanism that lets each token decide which other tokens are important.

The notebook first builds a simplified version of attention to explain the intuition.

Given a sequence of token embeddings, the model computes how strongly one token relates to the others. These scores are normalized into attention weights, and the final context vector is a weighted combination of the input tokens.

```text
attention score -> attention weight -> context vector
```

If a token should pay more attention to another token, that other token receives a larger weight.

This is one of the central ideas behind transformer models.

## 8. Self-Attention With Trainable Weights

After the simplified version, the notebook implements self-attention with trainable matrices:

- query weights
- key weights
- value weights

Each input token is projected into:

| Projection | Meaning |
| --- | --- |
| Query | What this token is looking for |
| Key | What this token offers for matching |
| Value | The information this token contributes |

```mermaid
flowchart LR
    X["Input token embedding"] --> Q["Query vector"]
    X --> K["Key vector"]
    X --> V["Value vector"]
    Q --> S["Similarity with keys"]
    K --> S
    S --> W["Attention weights"]
    W --> C["Context vector"]
    V --> C
```

The attention score is calculated using a dot product between queries and keys. The values are then combined according to the normalized attention weights.

## 9. Scaled Dot-Product Attention

The notebook explains why attention scores are divided by the square root of the key dimension.

Without scaling, dot products can become large when vector dimensions increase. Large scores make the softmax output too sharp, which can cause unstable gradients.

The scaled attention formula is:

```text
Attention(Q, K, V) = softmax((QK^T) / sqrt(d_k)) V
```

This scaling keeps the softmax distribution more stable during training.

## 10. Causal Attention

GPT is an autoregressive model. It generates text from left to right.

When predicting the next token, the model should only use previous tokens, not future tokens.

For example, while predicting token 3, the model can look at:

```text
token 1, token 2
```

but not:

```text
token 4, token 5, token 6
```

The notebook implements this using a causal mask.

```mermaid
flowchart TD
    A["Attention scores"] --> B["Apply upper-triangular mask"]
    B --> C["Set future positions to -inf"]
    C --> D["Softmax"]
    D --> E["Future tokens receive zero attention"]
```

This is essential for GPT-style text generation.

## 11. Multi-Head Attention

Single-head attention gives one attention pattern. Multi-head attention allows the model to learn multiple attention patterns in parallel.

Different heads can learn different relationships:

- grammar relationships
- subject-object relationships
- nearby token relationships
- long-range context relationships

The outputs from all heads are concatenated and projected back into the model dimension.

```mermaid
flowchart LR
    A["Input embeddings"] --> H1["Head 1"]
    A --> H2["Head 2"]
    A --> H3["Head 3"]
    H1 --> C["Concatenate"]
    H2 --> C
    H3 --> C
    C --> O["Output projection"]
```

This is one of the main reasons transformers are powerful: the model can attend to information in several different ways at the same time.

## 12. Building a GPT-Style Model

Once attention is implemented, the notebook builds the rest of the GPT architecture.

A GPT-style model contains:

- token embeddings
- positional embeddings
- repeated transformer blocks
- final layer normalization
- output layer for vocabulary logits

Each transformer block contains:

- layer normalization
- multi-head causal attention
- residual connection
- feed-forward network
- another residual connection

```mermaid
flowchart TD
    A["Input"] --> B["LayerNorm"]
    B --> C["Multi-head causal attention"]
    C --> D["Residual add"]
    D --> E["LayerNorm"]
    E --> F["Feed-forward network"]
    F --> G["Residual add"]
    G --> H["Block output"]
```

The model outputs logits over the vocabulary. The token with the highest logit is the model's most likely next-token prediction.

## 13. Training a GPT Model

The notebook trains a small GPT-style model using cross-entropy loss.

Cross-entropy measures how well the predicted next-token distribution matches the true next token.

Lower cross-entropy means the model is assigning higher probability to the correct next tokens.

The notebook also discusses perplexity, which is a common language modeling metric. Perplexity can be understood as how uncertain the model is. Lower perplexity means better prediction quality.

The training loop includes:

- forward pass
- loss calculation
- backward pass
- optimizer update
- periodic validation
- sample text generation during training

## 14. Decoding Strategies

After training, the notebook explores how to generate text.

### Greedy Decoding

Greedy decoding always selects the most likely next token.

This is simple and deterministic, but it can produce repetitive or dull output.

### Temperature Scaling

Temperature controls how sharp or flat the probability distribution is.

| Temperature | Effect |
| --- | --- |
| Low temperature | More confident, less random |
| High temperature | More diverse, more random |

### Top-k Sampling

Top-k sampling restricts the model to only the `k` most likely next tokens.

This prevents the model from sampling extremely unlikely tokens while still allowing variation.

The notebook combines temperature scaling and top-k sampling into a more flexible generation function.

## 15. Saving and Loading Weights

The notebook demonstrates how to save and reload model weights with PyTorch.

It saves:

- model parameters
- optimizer state

This is important because training can be expensive. Saving checkpoints allows a model to be reused without retraining from scratch.

## 16. Loading Pretrained GPT-2 Weights

After building the GPT model manually, the notebook loads pretrained GPT-2 weights.

This is a major step because pretrained models already contain knowledge learned from large-scale text training.

The notebook maps GPT-2 parameter tensors into the custom GPT implementation. This includes:

- token embedding weights
- positional embedding weights
- attention weights
- feed-forward weights
- layer normalization weights
- output projection weights

This shows how the architecture implemented from scratch relates to real GPT-2 models.

## 17. Classification Fine-Tuning

The first downstream fine-tuning task is spam classification.

The notebook uses the SMS Spam Collection dataset and converts the problem into a binary classification task:

```text
0 -> not spam
1 -> spam
```

The workflow is:

```mermaid
flowchart TD
    A["Download SMS dataset"] --> B["Balance spam and ham examples"]
    B --> C["Train / validation / test split"]
    C --> D["Tokenize messages"]
    D --> E["Pad or truncate sequences"]
    E --> F["Load pretrained GPT model"]
    F --> G["Replace output head"]
    G --> H["Fine-tune on labels"]
    H --> I["Evaluate accuracy"]
```

The model is adapted by replacing the output head so it predicts two classes instead of vocabulary tokens.

Final classification results stored in the notebook:

| Split | Accuracy |
| --- | ---: |
| Training | 97.21% |
| Validation | 97.32% |
| Test | 95.67% |

This section shows that a GPT backbone can be reused for classification, even though GPT is originally a generative model.

## 18. Using the Fine-Tuned Spam Classifier

After training, the notebook defines a helper function that classifies new text messages.

Example spam-style input:

```text
You are a winner you have been specially selected to receive $1000 cash.
```

The model predicts:

```text
spam
```

Example normal input:

```text
Hey, just wanted to check if we're still on for dinner tonight?
```

The model predicts:

```text
not spam
```

This turns the fine-tuned model into a usable classifier.

## 19. Instruction Fine-Tuning

The second major fine-tuning task is instruction fine-tuning.

Instead of predicting a class label, the model learns to generate helpful responses to instructions.

The dataset contains entries with:

- instruction
- optional input
- expected output

The notebook converts each example into an Alpaca-style prompt:

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
...

### Input:
...

### Response:
...
```

This format teaches the model the structure of instruction-following tasks.

The dataset split is:

| Split | Portion |
| --- | ---: |
| Train | 85% |
| Test | 10% |
| Validation | 5% |

## 20. Instruction Dataset and Collate Function

Instruction examples can have different lengths. Because neural networks train in batches, examples in the same batch must be padded to a common length.

The notebook implements a custom collate function that:

- tokenizes instruction-response examples
- pads shorter examples
- creates target token IDs
- masks padding tokens with `-100`
- optionally limits maximum sequence length
- moves tensors to the selected device

The `-100` mask is important because PyTorch's cross-entropy loss ignores targets with value `-100`. This prevents the model from learning from padding positions.

## 21. Fine-Tuning GPT-2 Medium on Instructions

The notebook loads GPT-2 medium with 355 million parameters and fine-tunes it on the instruction dataset.

The selected model is:

```text
gpt2-medium (355M)
```

The model is trained for one epoch in the stored run. During training, the notebook tracks training loss and validation loss.

After fine-tuning, the model is saved as:

```text
gpt2-medium355M-sft.pth
```

Large model weight files are excluded from Git through `.gitignore`.

## 22. Extracting Model Responses

After fine-tuning, the notebook generates responses for held-out test examples.

For each test example:

1. Format the instruction using the Alpaca-style prompt.
2. Generate tokens with the fine-tuned model.
3. Decode the generated tokens back into text.
4. Remove the original prompt from the generated text.
5. Store the remaining text as the model response.

Example from the notebook:

| Instruction | Reference response | Model response |
| --- | --- | --- |
| Rewrite the sentence using a simile. Input: The car is very fast. | The car is as fast as lightning. | The car is as fast as a cheetah. |
| What type of cloud is typically associated with thunderstorms? | Cumulonimbus. | Cumulus cloud. |
| Name the author of Pride and Prejudice. | Jane Austen. | The author is Jane Austen. |

This shows why instruction evaluation is harder than classification. Some answers are clearly correct, some are partially correct, and some are wrong.

## 23. Evaluation Methods

The notebook uses different evaluation methods for different task types.

### Classification Evaluation

For spam classification, evaluation is simple because the output is one of two labels.

```text
correct label == predicted label
```

Accuracy is appropriate here.

### Instruction Evaluation

For instruction-following, exact-match accuracy is too strict.

For example:

```text
Reference: The car is as fast as lightning.
Model:    The car is as fast as a cheetah.
```

The model did not match the reference exactly, but it still followed the instruction and produced a valid simile.

Because of this, the notebook uses an LLM-as-a-judge approach. A separate judge model compares the instruction, reference response, and model response, then assigns a score from 0 to 100.

Final stored judge result:

| Metric | Value |
| --- | ---: |
| Test examples | 110 |
| Successfully parsed scores | 103 |
| Average score over parsed scores | 32.14 |

Some judge responses were not parsed into integer scores during the stored run, so the average is calculated over the 103 successfully parsed scores.

## 24. Key Results

| Task | Result |
| --- | --- |
| Language modeling from scratch | Training and validation loss decrease during training |
| Spam classification | 95.67% test accuracy |
| Instruction fine-tuning | Model learns to generate task-specific responses |
| LLM-as-a-judge evaluation | Average score 32.14 over 103 parsed scores |

## 25. Main Lessons

This project shows that building an LLM pipeline is not only about the transformer model itself. A complete workflow includes:

- preparing text data correctly
- choosing a tokenizer
- creating input-target pairs
- understanding embeddings
- implementing attention
- applying causal masking
- building transformer blocks
- training with the right objective
- choosing decoding strategies
- loading pretrained weights
- adapting the model for downstream tasks
- evaluating outputs with task-appropriate metrics

The most important lesson is that evaluation depends on the task. Classification can be measured with accuracy, but instruction-following requires more flexible evaluation because multiple different responses can be valid.

## How to Run

### 1. Create an environment

Using `uv`:

```bash
uv sync
```

Or using `pip`:

```bash
pip install -r requirements.txt
```

### 2. Launch Jupyter

```bash
jupyter notebook
```

Open:

```text
Fine_tuned_LLM_Evaluation_final.ipynb
```

### 3. Optional API key for judge evaluation

The final evaluation section uses Groq as the API-based judge. Set:

```bash
GROQ_API_KEY=your_api_key_here
```

In Colab, store the same key in Secrets as:

```text
GROQ_API_KEY
```

The notebook does not require the API key until the final LLM-as-a-judge evaluation section.

## Repository Structure

```text
.
|-- Fine_tuned_LLM_Evaluation_final.ipynb   # Main notebook
|-- notebook_assets/                        # Images used by the notebook markdown cells
|-- gpt_download3.py                        # Helper for downloading GPT-2 weights
|-- the-verdict.txt                         # Small text corpus used for language modeling
|-- requirements.txt                        # pip dependencies
|-- pyproject.toml                          # uv/project dependencies
|-- uv.lock                                 # locked uv environment
`-- README.md                               # Project overview and learning guide
```

Generated model weights, downloaded GPT-2 files, and virtual environments are intentionally ignored.

## Attribution

This notebook was created as a study implementation while following and learning from Vizuara's YouTube lecture series:

[Building LLMs from scratch](https://youtube.com/playlist?list=PLPTV0NXA_ZSgsLAr8YCgCwhPIJNNtexWu&si=fZd6XsdtEDFI_oYj)

The code, concepts, and lesson flow in this project are based on what I learned from that playlist. Source URLs for external datasets and helper files are included inside the notebook where they are downloaded or used.

This repository is my study implementation and portfolio walkthrough of the end-to-end LLM development process.
