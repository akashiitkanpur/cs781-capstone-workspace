"""Gradio demo for Indian Legal LM 58M: continue a passage of Indian legal text."""

import os
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = os.environ.get("MODEL_ID", "akashiitkanpur/indian-legal-lm-58m")
HF_TOKEN = os.environ.get("HF_TOKEN")          # only needed while the model repo is private
CONTEXT = 1024

torch.set_num_threads(max(1, os.cpu_count() or 1))
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, token=HF_TOKEN, dtype=torch.float32).eval()

EXAMPLES = [
    "The appellant filed a writ petition under Article 226 of the Constitution of India challenging the "
    "order of the District Collector, contending that",
    "(1) Every application under sub-section (2) of section 12 shall be made in the prescribed form and "
    "shall be accompanied by",
    "The prosecution case, in brief, is that on the night of the incident the accused, armed with a lathi, "
    "entered the house of the complainant and",
    "The assessee filed its return of income for the assessment year 2014-15 declaring a total income of "
    "Rs. 12,45,000. The Assessing Officer, however,",
    "Heard learned counsel for the parties. The short question which arises for consideration in this "
    "appeal is whether",
]

BEST = "Best (greedy)"
SAMPLE = "Creative (sampling)"


def generate(prompt, mode, max_new_tokens, temperature, top_p, repetition_penalty):
    prompt = (prompt or "").strip()
    if not prompt:
        yield "", "Type or pick a legal passage first."
        return

    max_new_tokens = int(max_new_tokens)
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    budget = CONTEXT - max_new_tokens
    note = f"Prompt: {ids.shape[1]} tokens."
    if ids.shape[1] > budget:
        note = f"Prompt was {ids.shape[1]} tokens; only the last {budget} were used (context is {CONTEXT})."
        ids = ids[:, -budget:]

    kwargs = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        repetition_penalty=float(repetition_penalty),
        no_repeat_ngram_size=4,
        streamer=TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
    )
    if mode == SAMPLE:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        kwargs.update(do_sample=False)

    streamer = kwargs["streamer"]
    thread = Thread(target=lambda: model.generate(**kwargs))
    thread.start()
    text = ""
    for piece in streamer:
        text += piece
        yield text, note
    thread.join()
    yield text, note + f" Generated {len(tokenizer(text).input_ids)} tokens."


DESCRIPTION = """
# ⚖️ Indian Legal LM 58M

A **58.7M-parameter** language model trained **from scratch** on 200M tokens of Indian legal text
(Supreme Court and High Court judgments, tribunal orders and Acts) on a single T4 GPU.
Give it the start of a legal passage and it writes what might come next.

**Not legal advice.** The model often invents section numbers, case names, dates and holdings that
sound plausible. It continues text; it does not answer questions or follow instructions.
"""

with gr.Blocks(title="Indian Legal LM 58M") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=3):
            prompt = gr.Textbox(label="Legal passage to continue", lines=8,
                                placeholder="The appellant filed a writ petition under Article 226 ...")
            with gr.Row():
                run = gr.Button("Continue", variant="primary")
                clear = gr.Button("Clear")
            output = gr.Textbox(label="Model continuation", lines=10, interactive=False)
            info = gr.Markdown()
        with gr.Column(scale=2):
            mode = gr.Radio([BEST, SAMPLE], value=BEST, label="Decoding",
                            info="Greedy gave the best scores in the competition; sampling gives varied text.")
            max_new = gr.Slider(16, 256, value=128, step=8, label="Max new tokens")
            rep = gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="Repetition penalty")
            temp = gr.Slider(0.1, 1.5, value=0.7, step=0.05, label="Temperature (sampling only)")
            top_p = gr.Slider(0.5, 1.0, value=0.9, step=0.05, label="Top-p (sampling only)")
            gr.Markdown(
                f"Model: [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) · "
                "Code: [GitHub](https://github.com/akashiitkanpur/cs781-capstone)\n\n"
                "Runs on CPU, so 128 tokens take a few seconds."
            )
    gr.Examples(EXAMPLES, inputs=prompt, label="Try an example")

    inputs = [prompt, mode, max_new, temp, top_p, rep]
    run.click(generate, inputs, [output, info])
    prompt.submit(generate, inputs, [output, info])
    clear.click(lambda: ("", "", ""), None, [prompt, output, info])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
