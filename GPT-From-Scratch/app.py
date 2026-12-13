"""
Phase 8 - A simple web interface for text generation (Gradio)
=============================================================

Local:     python app.py --ckpt checkpoints/shakespeare_char/best.pt
Colab:     notebooks/08_documentation_deployment.ipynb launches it with a public share link.
"""

from __future__ import annotations

import argparse

import torch

from src.generate import generate_text
from src.model import GPT
from src.tokenizer import tokenizer_from_dict

DEFAULT_CKPT = "checkpoints/shakespeare_char/best.pt"

EXAMPLES = {
    "shakespeare": ["ROMEO:", "JULIET:\nO Romeo, Romeo!", "KING RICHARD III:\n", "First Citizen:\n"],
    "wikitext2": [" = The History of Rome = \n", " The city of", " In 1998 , the band"],
}


def load_model(ckpt_path: str = DEFAULT_CKPT, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = GPT.from_checkpoint(ckpt_path, device)
    return model, tokenizer_from_dict(ckpt["tokenizer"]), ckpt


def build_demo(ckpt_path: str = DEFAULT_CKPT, device: str | None = None):
    import gradio as gr

    model, tokenizer, ckpt = load_model(ckpt_path, device)
    cfg, meta = ckpt["model_config"], ckpt.get("dataset_meta", {})
    dataset = meta.get("dataset", "shakespeare")

    def respond(prompt, max_new_tokens, temperature, top_k, top_p, seed):
        seed = None if seed is None or seed < 0 else int(seed)
        return generate_text(
            model, tokenizer, prompt or "\n", int(max_new_tokens), float(temperature),
            top_k=int(top_k) if top_k else None,
            top_p=float(top_p) if top_p < 1.0 else None, seed=seed)

    about = (
        f"A **{model.num_params() / 1e6:.1f}M-parameter GPT** ({cfg['n_layer']} layers, "
        f"{cfg['n_head']} heads, {cfg['n_embd']}-dim embeddings, {cfg['block_size']}-token context) "
        f"built and trained from scratch in PyTorch on **{dataset}** with a "
        f"{meta.get('tokenizer', '?')}-level tokenizer "
        f"(best validation loss {ckpt['best_val_loss']:.3f})."
    )
    with gr.Blocks(title="GPT from Scratch") as demo:
        gr.Markdown("# GPT from Scratch\n" + about)
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", value=EXAMPLES.get(dataset, ["\n"])[0], lines=3)
                max_new = gr.Slider(10, 1000, value=300, step=10, label="Max new tokens")
                temperature = gr.Slider(0.0, 2.0, value=0.8, step=0.05,
                                        label="Temperature (0 = greedy)")
                top_k = gr.Slider(0, min(200, tokenizer.vocab_size), value=0, step=1,
                                  label="Top-k (0 = off)")
                top_p = gr.Slider(0.05, 1.0, value=1.0, step=0.05, label="Top-p (1.0 = off)")
                seed = gr.Number(value=42, precision=0, label="Seed (-1 = random)")
                button = gr.Button("Generate", variant="primary")
            with gr.Column(scale=2):
                output = gr.Textbox(label="Generated text", lines=22)
        gr.Examples(examples=[[p] for p in EXAMPLES.get(dataset, ["\n"])], inputs=[prompt])
        inputs = [prompt, max_new, temperature, top_k, top_p, seed]
        button.click(respond, inputs=inputs, outputs=output)
        prompt.submit(respond, inputs=inputs, outputs=output)
    return demo


def main():
    parser = argparse.ArgumentParser(description="Gradio demo for a trained GPT checkpoint")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--share", action="store_true", help="create a public share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_demo(args.ckpt, args.device).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
