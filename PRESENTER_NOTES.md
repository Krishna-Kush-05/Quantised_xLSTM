# Presenter Notes: Compression Lab

## Four-minute talk track

### Overview

“This demo asks a practical question: can we store a small language model in less space while keeping its behavior close to the original? Phones and small boards have limited memory. We compared the original xLSTM with nine smaller variants and measured the changes. The numbers here come from the experiment records. Sizes are calculated and checked against real packed files; speed on real devices is future work.”

### Shrink it yourself

“Here I can choose a compression method and one of the study prompts. The size, same-answer percentage, and confusion score update from the recorded results. The plot links that choice to the other measured variants. Stored text samples give us a feel for the model, but simple writing is expected from a small model. This checkout has no local checkpoints, so live next-word probabilities are disabled. I’m not showing made-up predictions.”

### See the damage

“This view can compare token-by-token changes when the model weights are available. They are not in this checkout, and the saved experiment files do not contain token-by-token damage results, so the colored passage is unavailable. The component diagram below uses the recorded sensitivity tests. It shows that the up and down projections were more fragile in that comparison, which is why the mixed method protects them.”

### Will it fit my device?

“I can use the device buttons or set a custom storage budget. The advisor keeps the same rule: among the variants that fit the recorded size budget, it recommends the one with the lowest recorded confusion score. This is a size comparison, not a test that the model was installed or ran quickly on that device. The embedding table also creates a lower bound on how small this model can become.”

### Evidence

“This last tab separates measured results from calculations and future work. Selected packed files were reloaded and their scores closely matched the in-memory results. The CPU 8-bit run is a separate reference. Model sizes and device fit are calculated. We have not measured phone or board speed, energy, or battery use. The claim list and closed detail panels let you inspect the supporting records.”

## Likely questions

1. **Will this run like ChatGPT on embedded devices?**

   No. This is a 25-million-parameter research model. Some phone and larger-board storage budgets can hold a recorded variant, but the variants do not fit on microcontrollers. On-device speed is future work; we have not measured it.

2. **Why is the text simple?**

   The model is small by design. The stored text is context; the research question is whether compression preserves its predictions and measured behavior.

3. **Can you show the live next word now?**

   Not in this checkout. The trained checkpoint files are missing, and the recorded files do not include per-prompt next-word probabilities. The app therefore shows only recorded size, agreement, and confusion values.

4. **Are the compressed weights running as true low-bit weights?**

   No. The main compression methods are simulated in PyTorch with ordinary floating-point tensors. Selected packed files were checked separately against their calculated sizes and scores.

5. **What does “same answer as the original” mean?**

   It is the recorded percentage of test positions where a variant selected the same next token as the original reference. It is not a general writing-quality score.

6. **Why include two SparseGPT 75% scores?**

   The app records 81.98 for its single-seed result. The paper reports 81.80 as a three-seed mean. They summarize different runs and should not be treated as identical.

7. **Does the advisor prove the model will run on a phone or board?**

   No. It compares stored model size with a budget. It does not measure runtime memory, loading behavior, or speed on that device.

8. **What would you test next?**

   Find the trained checkpoints, then run the packed model on a target phone or board and measure peak memory, latency, energy, and battery impact with a defined workload.
