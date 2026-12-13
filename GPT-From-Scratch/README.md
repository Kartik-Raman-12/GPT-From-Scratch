# GPT from Scratch: a Decoder-Only Transformer in PyTorch

Implement, train, evaluate and analyse a GPT-style language model, building every component by hand: tokenizer, attention, decoder block, model, training loop and sampling. Everything runs on **Google Colab** (free T4 GPU).

| Phase | Notebook | Open | Code |
|---|---|---|---|
| 1 · Dataset and tokenization | `01_dataset_tokenization.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/01_dataset_tokenization.ipynb) | `src/tokenizer.py`, `src/data.py` |
| 2 · Attention mechanism | `02_attention_mechanism.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/02_attention_mechanism.ipynb) | `src/attention.py` |
| 3 · Transformer decoder block | `03_transformer_decoder.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/03_transformer_decoder.ipynb) | `src/transformer_block.py` |
| 4 · GPT architecture | `04_gpt_architecture.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/04_gpt_architecture.ipynb) | `src/model.py` |
| 5 · Model training | `05_model_training.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/05_model_training.ipynb) | `src/train.py` |
| 6 · Text generation | `06_text_generation.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/06_text_generation.ipynb) | `src/generate.py` |
| 7 · Experiments and analysis | `07_experiments.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/07_experiments.ipynb) | `src/experiments.py`, `src/visualize.py` |
| 8 · Documentation and deployment | `08_documentation_deployment.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/GPT-From-Scratch/blob/main/notebooks/08_documentation_deployment.ipynb) | `app.py`, `tests/` |

## Why build it from scratch?
Calling a pretrained model through an API teaches you how to use GPT. Building one teaches you how it **works**: why attention is scaled by √dₖ, what the causal mask prevents, why residual connections make deep stacks trainable, how the loss turns into perplexity, and how temperature and nucleus sampling trade correctness for diversity. Every one of these is implemented here in plain PyTorch and checked with a test or a small experiment.

## Architecture

![GPT architecture](docs/architecture.svg)

```mermaid
flowchart TB
    A["Input text"] --> B["Tokenizer: character-level or BPE"]
    B --> C["Token IDs (B, T)"]
    C --> D["Token embedding"]
    C --> E["Position embedding"]
    D --> F(("+"))
    E --> F
    F --> G["Dropout"]
    G --> H
    subgraph H["Decoder block × N"]
        direction TB
        H1["LayerNorm"] --> H2["Masked multi-head self-attention"]
        H2 --> H3(("+ residual"))
        H3 --> H4["LayerNorm"]
        H4 --> H5["Feed-forward: C → 4C → C, GELU"]
        H5 --> H6(("+ residual"))
    end
    H --> I["Final LayerNorm"]
    I --> J["LM head, tied to the token embedding"]
    J --> K["Softmax: next-token probabilities"]
    K --> L["Sampling: temperature, top-k, top-p"]
    L -. "append and repeat" .-> C
```

| Component | Implementation |
|---|---|
| Tokenizers | character-level (65 symbols); byte-level **BPE trained from scratch** with incremental pair counting; GPT-2's tokenizer (via `tiktoken`) for reference |
| Attention | `softmax(QKᵀ/√dₖ + M)V` written by hand, verified equal to `F.scaled_dot_product_attention`; fused kernel used for training speed |
| Block | pre-LayerNorm residual block (GPT-2 style), FFN with 4× expansion and GELU |
| Model | learned positional embeddings, weight tying, GPT-2 initialisation (residual projections scaled by 1/√(2·n_layer)) |
| Training | AdamW with decay on 2-D weights only, linear warm-up + cosine decay, gradient clipping, mixed precision (fp16 + gradient scaling on a T4, bf16 on Ampere), best/last checkpoints and **resume** after a Colab disconnect |
| Evaluation | random-batch estimates while training, plus an exact full pass (optionally with overlapping windows), perplexity, **bits per character**, **per-word perplexity** |
| Generation | greedy, temperature, top-k, top-p; repetition / diversity / spelling metrics |

Default model: 6 layers, 6 heads, 384-dimensional embeddings, 256-character context, dropout 0.2, **10.8M parameters**. It is the same configuration as Karpathy's nanoGPT "baby GPT", whose README reports a best validation loss of about 1.47 on Tiny Shakespeare.

## Quick start on Google Colab
1. **Put the project in Google Drive.** Unzip it on your computer, then in Google Drive use *New → Folder upload* to put the `GPT-From-Scratch` folder into **My Drive**, so that the path is `My Drive/GPT-From-Scratch/src/...`. (Once the project is on GitHub and personalised in notebook 08, the *Open in Colab* badges above work too: the setup cell then clones the repository into your Drive.)
2. **Open a notebook.** In Drive, double-click `notebooks/01_dataset_tokenization.ipynb` and choose *Open with → Google Colaboratory*.
3. **Use a GPU for notebooks 05–08:** *Runtime → Change runtime type → T4 GPU*. The notebooks already request one.
4. **Run the setup cell.** It mounts Drive (approve the pop-up), finds the project and makes `src/` importable. Then use *Runtime → Run all*.
5. Work through the notebooks in order. Data, checkpoints and figures are written back to the project folder in your Drive, so every notebook can pick up where the previous one stopped.

| Notebook | Rough time on a T4 |
|---|---|
| 01–04 | 1–3 min each (no GPU needed) |
| 05 | 10–20 min (+ about as long again for the optional WikiText-2 run) |
| 06 | 2–5 min |
| 07 | 30–40 min (each experiment can be run on its own) |
| 08 | 1–2 min |

Without a GPU the notebooks switch to a **QUICK mode** (small models, few iterations) so that everything still runs end to end, just with weaker results.

## Datasets
| Dataset | Size | Tokenizer | Used for |
|---|---|---|---|
| [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) | 1.1M characters | character-level (65) | main model and experiments |
| Tiny Shakespeare | 1.1M characters | BPE (512, ours) | tokenizer comparison |
| [WikiText-2 (raw)](https://huggingface.co/datasets/Salesforce/wikitext) | ~2M words | BPE (4,096, ours) | "then experiment with WikiText-2": test perplexity per token and per word |

OpenWebText (~9B tokens) is the natural next step but needs far more compute than a free Colab GPU provides.

## Experiments
Each experiment changes **one** setting and holds everything else fixed (data, seed, iterations, schedule), recording training loss, validation loss, perplexity, training time, number of parameters and generation quality.

| # | Research question | Variants |
|---|---|---|
| 1 | How does the number of attention heads affect performance? | 1, 2, 4, 8 heads at constant width (identical parameter count) |
| 2 | How does increasing decoder depth affect language modelling? | 1, 2, 4, 6 layers |
| 3 | What happens when context length increases? | 32–256 tokens at a constant number of tokens per batch, plus loss by position in the window |
| 4 | How does temperature affect generated text? | T = 0.2 … 2.0: valid-word rate, distinct-2, rep-4, novelty |
| 5 | How does model size affect training time and perplexity? | about 0.1M → 10.8M parameters |
| ✚ | What do trained attention heads look at? | attention maps and mean attention distance per head |

## Results
<!-- RESULTS:START -->
*Run notebooks 05–07, then section 4 of notebook 08, to fill in this section automatically with your own numbers and figures.*
<!-- RESULTS:END -->

## Project structure
```
GPT-From-Scratch/
├── notebooks/
│   ├── 01_dataset_tokenization.ipynb
│   ├── 02_attention_mechanism.ipynb
│   ├── 03_transformer_decoder.ipynb
│   ├── 04_gpt_architecture.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_text_generation.ipynb
│   ├── 07_experiments.ipynb
│   └── 08_documentation_deployment.ipynb
├── src/
│   ├── tokenizer.py          # char, BPE (from scratch), GPT-2 reference
│   ├── data.py               # download, split, tokenize, save, batch
│   ├── attention.py          # scaled dot-product, causal mask, multi-head
│   ├── transformer_block.py  # LayerNorm, feed-forward, decoder block
│   ├── model.py              # GPT
│   ├── train.py              # training loop, presets, evaluation, CLI
│   ├── generate.py           # sampling + output analysis, CLI
│   ├── experiments.py        # controlled experiment runner
│   └── visualize.py          # plots
├── experiments/
│   ├── attention_heads/      # each folder: README + results.csv/json + figures
│   ├── model_depth/
│   ├── context_length/
│   ├── temperature/
│   └── model_size/
├── results/
│   ├── loss_curves/
│   ├── attention_maps/
│   └── summary.md            # written by notebook 07
├── docs/architecture.svg
├── tests/test_gpt.py
├── app.py                    # Gradio web interface
├── requirements.txt
└── README.md
```
`data/` and `checkpoints/` are created when you run the notebooks and are not committed to git.

## Command line
Every notebook step also works as a script, from the project root:
```bash
pip install -r requirements.txt
python -c "from src.data import prepare_dataset; prepare_dataset('shakespeare', 'char')"
python -m src.train --preset shakespeare_char                  # --resume true to continue
python -m src.generate --prompt "ROMEO:" --temperature 0.8 --top_k 50 --num_samples 3
python app.py --share                                          # web demo
python -m pytest -q tests                                      # tests
```

## Possible extensions
- **KV cache** for generation: reuse past keys and values instead of recomputing the whole context at every step.
- **Rotary positional embeddings (RoPE)** in place of learned positions, so the model can be run on contexts longer than it was trained on.
- Load OpenAI's GPT-2 (124M) weights into the same architecture and compare against the from-scratch model.
- Fine-tune the Shakespeare model on a single play or character.

## References
- Vaswani et al., *Attention Is All You Need*, 2017
- Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT), 2018; *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE), 2016
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW), 2019
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (nucleus sampling), 2020
- Merity et al., *Pointer Sentinel Mixture Models* (WikiText), 2016
- Andrej Karpathy, [char-rnn](https://github.com/karpathy/char-rnn) (Tiny Shakespeare) and [nanoGPT](https://github.com/karpathy/nanoGPT)
