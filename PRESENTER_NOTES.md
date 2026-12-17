# Presenter Notes: Compression Lab

## Four-minute talk track

### Hero

“Today I’ll show a small research experiment about compressing an xLSTM language model. The headline is that some methods make the stored model much smaller while keeping its next-word choices close to the original. These are research measurements, not a claim that the model is ready to replace a hosted assistant.”

### The problem

“Phones and boards have limited memory. A model that is accurate but too large cannot be loaded there. This chart compares several recorded variants with indicative memory references. The reference lines are a guide to scale; they are not device tests. The hatched part marks the embedding-table floor shown in this demo.”

### What we did

“We started with a small language model, applied quantization, pruning, or a mixed recipe, measured prediction quality and agreement, and then used the stored sizes and quality results in a budget recommendation. The same test setup gives us a way to compare the trade-offs.”

### Did compression break the model?

“The first comparison asks what word each model expects next. When local checkpoints are present, the page can show live top-five predictions. Without them, it uses the measured test-set agreement and accuracy records. The all-variant chart is a quick way to see how often each compressed model makes the same top choice as FP16. The stored text samples are included for context, but fluent writing is not the proof: this is a small model, and the research question is whether compression changes its behavior.”

### Shrinking methods compared

“The Pareto view puts model size beside test perplexity, where lower perplexity is better. GPTQ INT4 and the mixed method occupy a much smaller size range than FP16 while retaining much more agreement than aggressive pruning. SparseGPT 75% is shown with its app result; the paper’s three-seed mean is reported separately in the README.”

### Budget Advisor

“The advisor takes a storage budget and selects the eligible variant with the lowest recorded test perplexity. The device buttons are convenient budget examples, not evidence that the model was installed or measured on those devices. A low budget can also expose that the model’s embedding table is already a substantial part of its storage.”

### What we proved / what we did not

“We measured model quality and agreement, and checked selected calculated sizes against real packed files. The main compression path is simulated in PyTorch, so those weights still run as ordinary floating-point tensors. We did not measure latency, energy, or battery use on phones or boards. Those are future device tests.”

### Appendix

“The appendix contains the detailed heatmap, sensitivity records, claims audit, gate statistics, measurements, figures, and metric definitions. Those details let you inspect how the summary connects to the recorded evidence.”

## Likely questions

1. **Will this run like ChatGPT on embedded devices?**

   No. It is a 25-million-parameter research model, not a hosted assistant. Some phones and larger boards have enough memory for a variant; microcontrollers and ESP32-class devices do not fit the recorded variants. On-device speed is future work, and we have not measured it.

2. **Why is the text simple?**

   The model is small by design. The text samples provide context; the research question is whether compression preserves the model’s predictions and measured behavior.

3. **Are the compressed weights really running as 4-bit or sparse values?**

   No. The main PyTorch variants simulate compression while running as ordinary floating-point tensors. Selected packed files were checked separately against their calculated sizes.

4. **What does “agreement” mean here?**

   It is the recorded percentage of test-set positions where a variant chose the same top next token as the FP16 reference. It is not a general score for writing quality.

5. **Why include both SparseGPT perplexity figures?**

   The app records 81.98 for its single-seed result. The paper reports 81.80 as a three-seed mean. They are different summaries, so the page does not treat them as interchangeable.

6. **Does the Budget Advisor prove a model fits a particular device?**

   No. It compares recorded model size with the budget entered. Device memory also has other users, and actual loading, runtime memory, and speed were not tested here.

7. **What does the CPU INT8 result demonstrate?**

   It is a separate reference measurement using PyTorch dynamic INT8 on CPU. It does not establish speed gains for the simulated quantized or pruned variants.

8. **What would you test next?**

   Load a packed implementation on the target phone or board, then measure peak memory, latency, energy, and battery impact with a clearly defined workload.
