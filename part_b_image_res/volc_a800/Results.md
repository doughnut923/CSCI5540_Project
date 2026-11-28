# Part B results: varying image resolution

All three implementations completed a two-step Low trial and the full benchmark on the same eight A800-SXM4-80GB GPUs. Each sample contained two images. Within each workload, all methods processed identical images in identical order, with four samples per optimizer update.

| Implementation | Low (ms/step) | Medium (ms/step) | High (ms/step) | High vs. Low |
| --- | ---: | ---: | ---: | ---: |
| BigMac (fused pipeline) | 729.5 | 779.9 | 774.0 | +6.1% |
| DistTrain | 660.3 | 707.8 | 721.5 | +9.3% |
| Optimus-inspired pipeline | 358.8 | 393.1 | 395.4 | +10.2% |

Each cell is the mean timed training step after one warm-up. Low, Medium and High covered 375 distinct samples in 94, 186 and 129 measured steps respectively. The timer includes forward, backward, communication and the optimizer update. Image preparation and one-time planning are outside this interval.

All three took longer per step on High than on Low. The Optimus-inspired implementation had the lowest step time in every workload. BigMac took slightly longer on Medium than on High. Each cell was run once with seed 1234, so small differences should be interpreted cautiously.

The bucket schedule repeats some samples. The mean visual-token count of the examples actually processed rose from 162 on Low to 221 on High. Resolution variability and the amount of visual work therefore both affect the comparison. Reweighting the measured bucket times to the original sample mix still gives a High-over-Low increase of about 6% to 9% across implementations. Their GPU layouts and gradient handling also differ, so the measured speed differences reflect the complete implementations.

In Part C, the BigMac image-count test kept the visual budget at 576 tokens per sample and measured 140.5 ms on Low and 142.1 ms on High (+1.1%). That experiment used two A800s and trained the projector. Part B used eight A800s and updated the full model. The trends are consistent with visual workload mattering more than image count alone in these tests. Absolute step times across B and C cannot isolate either effect. [Part C results](https://github.com/doughnut923/CSCI5540_Project/pull/7)

[Full results with throughput and peak GPU memory](recorded/part_b_comparison.csv) · [Timed steps](recorded/timed_steps.csv.gz) · [Configuration](recorded/configuration.json)
