# Demo guide and video script

## 1. Where everything is

| What | Where | Who can open it |
|---|---|---|
| All project files | `G:\My Drive\CS781_Capstone` (Google Drive for desktop must be running) | You |
| Legal assistant | `CS781_Capstone\legal_assistant\Start Legal Assistant.bat` → opens http://127.0.0.1:7861 | Your laptop only |
| Base-model demo (Space) | https://huggingface.co/spaces/akashiitkanpur/indian-legal-lm-58m-demo | You, logged in (private) |
| All 7 models (Collection) | https://huggingface.co/collections/akashiitkanpur/indian-legal-lm-58m-6b1d78757e2c851c14c1f330 | You, logged in (private) |
| Project overview | https://github.com/akashiitkanpur/cs781-capstone-workspace | Anyone |
| Course code, all 7 phases | https://github.com/akashiitkanpur/cs781-capstone | Anyone |
| Explainer page | https://claude.ai/artifact/7kxNFozWZXcL99smDxzybh | You (share it from its page) |
| Final report | `CS781_Capstone\final_submission\CS781-CP-Akash-Kumar-261110008-report.pdf` | You |
| Screenshots | `CS781_Capstone\docs\` | Anyone, via GitHub |

**On someone else's computer:** GitHub works. The Hugging Face links show 404 until the repos are made public. The assistant runs only on your laptop, so do live demos from your laptop.

## 2. Getting ready from a fresh start (about 10 minutes)

1. **Start the assistant:** double-click `Start Legal Assistant.bat` and wait for the page to open.
2. **Warm it up once** (first runs are slow):
   - Pick **"Dev judgment 2"**, tick **"Write a summary"**, click **Analyse**. The summary takes about 3 minutes.
   - In **Chat**, click **"What did the court decide, and why?"** The first answer takes about a minute while phi4-mini loads; after that, 10–30 seconds.
3. **Open browser tabs in this order:** GitHub README → explainer page → Hugging Face Space → Collection → assistant.
4. **Log in to Hugging Face** in that browser, or the Space and Collection show 404.
5. **Tidy the screen:** close other tabs and apps, turn on Do Not Disturb (Focus), set browser zoom to 110–125%, press **F11** for full screen.
6. **Recorder:** **Win + Shift + R** (Snipping Tool) records the screen with your microphone. Trim in **Clipchamp** (comes with Windows 11). Use a headset or earphone mic in a quiet room.

## 3. Video script (about 5 minutes)

Record one scene at a time and join them in Clipchamp. Cut the waiting parts.

### Scene 1: Hook (0:00–0:20)
**Show:** GitHub README, top with the screenshots.
**Say:** "Hi, I'm Akash. For my CS781 capstone at IIT Kanpur, I built a legal language model from scratch, with no borrowed model. I taught it six legal tasks, and I built an assistant that reads a judgment and answers questions about it. Let me show you how it works."

### Scene 2: The challenge (0:20–0:50)
**Show:** explainer page, top section with the layer stack.
**Say:** "The rules were strict. Design your own model, between 50 and 300 million parameters. Use only the official Indian legal data. No pretrained weights. And I had one free Colab GPU, a Tesla T4. The project has seven layers, from the data at the top to the assistant at the bottom."

### Scene 3: Building the base model (0:50–1:50)
**Show:** click layers 1, 2 and 3 in the stack; scroll to "The base model, part by part", then to the perplexity bars.
**Say:**
- "It read 200 million tokens of judgments from the Supreme Court, High Courts and Tribunals, plus Acts."
- "I trained my own tokenizer, so legal words like 'appellant' stay as one piece."
- "The model is a small transformer, the same family as GPT and Llama: 10 blocks and 58.7 million parameters."
- "It learns by guessing the next word, again and again."
- "I trained four different designs on the same data. The simplest one, standard multi-head attention, did best, with a perplexity of 12."

### Scene 4: Live, the base model (1:50–2:20)
**Show:** the Hugging Face Space. Type `The appellant was convicted under Section` and click generate.
**Say:** "This runs entirely inside the browser. The model is shrunk to 79 megabytes. Give it the start of a legal sentence and it continues in legal style. On the official test it scored a BERTScore of 0.836, rank 29 out of 141."

### Scene 5: Six legal tasks (2:20–3:00)
**Show:** explainer, the "Six legal jobs" cards, then the results table.
**Say:**
- "Next, I taught the same model six jobs: finding names like judges, parties and statutes; labelling each sentence's role; predicting who wins; finding which statutes apply; writing summaries; and finding earlier cases a judgment relies on."
- "For most of these I trained less than 1% of the weights, using a method called LoRMA+."
- "Judgment prediction, for example, scored a macro-F1 of 0.743."

### Scene 6: Live, the legal assistant (3:00–4:30), the main part
**Show:** the assistant. Pick "Dev judgment 2". Untick the summary to save time, or keep it and cut the wait. Click **Analyse**.
**Say while it runs:** "Now the assistant. I give it a real Supreme Court judgment. All six of my models run on it, on a normal laptop, no GPU."

**Show:** **Overview** tab.
**Say:** "It predicts the appeal was accepted, with 95% confidence. These are the court's ruling sentences, picked out by the structure model. And here are the key people: the court and the counsel for each side."

**Show:** **Entities**, then **Structure**, then **Similar cases** (click one row).
**Say:** "Here every name is highlighted by type. Here the judgment is split into facts, arguments and ruling. And here are the most similar earlier cases, out of a library of 1,023."

**Show:** **Chat** tab, click **"What did the court decide, and why?"**
**Say:** "My base model can only continue text. It was never taught to answer questions. So for chat, I hand the judgment and my models' findings to a small chat model, phi4-mini, running locally. On a check of 85 questions, it answered 94% correctly."

### Scene 7: Honest limits and release (4:30–4:50)
**Show:** the Hugging Face Collection, then the explainer's "What it cannot do yet" section.
**Say:** "All seven models are packaged in standard Hugging Face format. These are small research models, so they make mistakes. For example, the summary can mix up which court decided what. It's a demonstration, not legal advice."

### Scene 8: Close (4:50–5:00)
**Show:** GitHub README.
**Say:** "Everything is on my GitHub; the link is below. Thanks for watching."

## Speaking tips
- Speak slower than feels normal; pause after each number.
- Point the mouse at what you're talking about, then keep it still.
- Practise each scene once before recording it.
- If you stumble, pause two seconds and say the sentence again; cut the mistake later.

**Before posting:** Scenes 4 and 7 show Hugging Face pages that are still private. The video is fine to post, but links to them will 404 until the repos are public.
