# Work on the GPU Machine: Stages and What Each One Must Establish

This document describes the work on the remote RTX 5090 machine as a sequence of stages. It deliberately does not prescribe commands or code. Each stage says what we want to know, what counts as passing, what to do if it fails, and what the stage hands on to the next one. How each check is implemented is left to the codebase.

## Why the stages exist

Everything that runs on the GPU machine has already been built and tested on the Mac. That is not enough. The digitizer may produce slightly different results under CUDA, bf16 may behave differently on this GPU, the data loader may be too slow for this machine, and the real speeds may be far from the assumptions in the design. Any of these can turn a long run into wasted GPU time or, worse, into results built on data that differs from what we tested.

So the work starts small and grows only after each stage has been measured and checked. The first three stages run nothing at full scale. They establish that the machine produces correct data (not identical data: CUDA is a different device class from the Mac's MPS, so its numbers differ slightly by design), measure how fast everything really is, and turn those measurements into a time plan. Only then do the long jobs start.

## General rules for every stage

No stage begins until the previous stage has passed. Every measurement and every decision is written down in a stage report kept with the run's logs, so that later results can be traced back to the settings that produced them. Code reaches the machine only through version control, so the Mac and the GPU machine always run the same commit; nothing is edited directly on the machine. Long jobs must survive a dropped SSH connection, and every job writes its progress to log files that can be followed remotely.

## Stage 1: Machine check

**What we want to know.** Whether this machine can run our training code correctly at all, before any real data is involved.

**What we check.** The installed PyTorch recognises the RTX 5090 and supports its architecture. A training step in bf16 runs, and its loss is close to the same step in full precision. We find the largest micro-batch of full-size lead inputs (384 × 768, bf16) that fits in GPU memory, and record its peak memory. The effective batch of 64 is not loaded at once: it is micro-batch × gradient accumulation (32 × 2 in the CUDA machine file), so what must fit is the micro-batch, not 64. A short training run on synthetic shards can be interrupted and resumed: it continues from the same step, data position and random state, and its losses stay within a small tolerance of an uninterrupted run. Bit-exact equality is not expected here, because cuDNN's auto-tuned kernels are not deterministic; it holds only on the Mac and the CPU. The pretrained backbone weights load from the local file without any network access.

**Passing means.** All of the above hold.

**If it fails.** The fix is to the environment or to a configuration value, not to the training logic, which was already verified on the Mac. Nothing else starts until this stage passes.

**Hands on.** A confirmed working environment, the largest micro-batch that fits and its peak memory.

## Stage 2: Pilot run on a small slice

**What we want to know.** Whether the whole pipeline produces correct data on the RTX, where to place the digitizer on the GPU, and how fast each part really runs on this machine.

**The slice.** The golden files (4 pages with their expected renders in the repository; the design planned 20), plus the 182 images already digitized on the Mac with adapter 1.1 for the plane B check, plus enough further images of mixed acquisition type (scans and photos) to reach about 200. The Mac's results for the 182 images are not in version control and must be copied over for comparison only; they are never mixed into the build's cache.

### Does the machine produce correct data?

The steps that do not depend on the device must be identical to the Mac's. Given the same digitizer results, the renderer's lead inputs must be byte-identical to the golden files, and the label builder must reproduce the golden labels. A mismatch here means a library version differs (image decoding or encoding, typically) and must be fixed before going further.

The digitizer itself is not expected to match the Mac. CUDA and the Mac's MPS are different device classes by design (ADR-008, ADR-024, ADR-033): their convolution kernels round differently, and the digitizer makes discrete decisions (which grid line, which lead box, whether to retry a page turned 180°) that a small numeric difference can flip. A per-image tolerance such as 0.01 mV would therefore fail on correct output. Instead, on the 182 images, the RTX's errors against the ground-truth signals must match the Mac's statistically: the same failure rate and reasons, a similar median error and a similar share of regions above 0.1 mV, and the same pages turned 180°. A few pages may change outcome; each such page is looked at, and a systematic shift in the error distribution stops the stage.

### Where does the digitizer run on the GPU?

The digitizer runs either entirely on the GPU (`gpu`) or with only its U-Nets on the GPU (`hybrid`). The two give slightly different numbers, so they are different device classes, and the choice fixes the cache: it cannot change once the full build starts. We time both and compare their outputs, and keep the faster placement unless its outputs are worse.

### How fast and how reliable is the digitizer here?

### How fast and how reliable is the digitizer here?

On the pilot images we measure the time per image and the failure rate with its reasons, with the chosen placement. We try several numbers of digitizer processes sharing the GPU and keep the one with the highest images per hour. The failure rate should be in line with the Mac's on the same images (3 of 182 failed there); a much higher rate, or many failures with the same reason, points to a problem on this machine.

### How fast and how healthy is training here?

From the pilot images we build a small set of shards and run a short training. We measure how many lead regions per second it trains, the peak GPU memory, and GPU utilisation. We also measure the data loader's speed on its own, without the model. If GPU utilisation is low, the loader is the bottleneck, and we increase its workers or reduce its work until utilisation is consistently high.

We run an overfit test on the GPU: on about 64 fixed regions with augmentation off, the loss must fall almost to zero. This confirms the model learns under CUDA and bf16. This test has not been run on the Mac, and the trainer has no way yet to train on a fixed small set of regions; that must be added and tried on the Mac before this stage.

**Passing means.** The device-independent steps reproduce the golden files exactly, the digitizer's error distribution matches the Mac's, a placement is chosen, the digitizer runs with an acceptable failure rate, training learns, and every speed has been measured.

**Hands on.** The chosen digitizer placement and process count, loader worker count and micro-batch, and four measured speeds: digitizer images per hour, training regions per second, loader regions per second, and peak training memory.

## Stage 3: Time plan from the measurements

**What we want to know.** Whether the full run fits the GPU time we have, and if not, what to shrink.

**What we work out.** With the measured digitizer rate, the time to digitize the test, calibration and validation splits (which must be complete) and how many train images can follow in the remaining time. If one image takes $t$ seconds of effective throughput, digitizing $N$ images takes

$$T_{\text{digitize}} \approx \frac{N \times t}{3600}\ \text{hours}.$$

With the measured training speed, the time for one epoch and for one ensemble member, and therefore how many members and ablations fit. We also decide whether the digitizer and training will share the GPU at any point or run strictly one after the other, based on the measured memory use.

**Decisions this stage makes.** How many train images to digitize (never fewer than 5,000), the epoch size, how many ensemble members to plan for, which ablations to keep, and whether to drop the input resolution. Any cut follows the cut order in the design document. These decisions are made now, before the long jobs start, not halfway through them.

**Hands on.** A written time plan with every setting the long jobs will use.

## Stage 4: Full data build

**What we want to know.** Whether the full dataset has been turned into correct, complete training, calibration and test data.

**What happens.** Every image is indexed and every record assigned to train, validation, calibration or test. The digitizer runs over the images in the order test, calibration, validation, train, with the placement chosen in Stage 2. As each split finishes, its labels and shards are built on the CPU, and the baselines are computed from the cache. Digitization stops once test, calibration and validation are complete and the train data has reached the size set in Stage 3. Validation must be complete because training stops early on it and the go/no-go decision compares validation scores.

**Built before this stage.** The two baselines (E1) do not exist in the codebase yet. They run on the CPU from the cache, but they must be built and tested on the Mac before this stage, or the baseline check below and the decision in Stage 5 cannot be made.

**What we check.** Test and calibration are fully digitized. The failure rate and its reasons look like the pilot's. Overlays drawn for a handful of random pages sit on the ink. Very few regions are marked unlabelable. The error distribution is reviewed, in particular the share of regions above each tolerance; if almost no regions are bad, the headline tolerance is reconsidered now. Shard counts match the label table, and every file carries the same split fingerprint. Both baselines have a score for every validation, calibration and test region.

**Hands on.** Train, validation, calibration and test shards, the label table, the result cache, and baseline scores.

## Stage 5: First model and the go/no-go decision

**What we want to know.** Whether the learned inspector actually beats the simple baselines, before more GPU time goes into it.

**What happens.** The first ensemble member trains on the train shards and uses the validation shards to decide when to stop.

**What we watch during training.** The loss falls with no non-finite values, checkpoints are written regularly, GPU utilisation stays high, and the validation ranking score rises from epoch to epoch.

**The decision.** We compare the model's validation Spearman correlation with both baselines'. If the model is better than both, we continue. If it is not, training stops and the labels and lead inputs are inspected before any further GPU time is spent. If the problem cannot be fixed in time, the bundle can use baseline 2 instead; the guarantee still holds and the write-up reports the result honestly.

**Hands on.** One trained member and a recorded go/no-go result.

## Stage 6: Ensemble and ablations

**What we want to know.** Whether the remaining members train as well as the first, and how much each input channel and the ensemble contribute.

**What happens.** The remaining members train with the same settings and different seeds, then the ablations run on their short schedule if time allows, the image-only ablation first.

**What we check.** Every member finished, and their validation scores are close to each other. A member far below the rest means its run went wrong and should be investigated or dropped.

**Hands on.** The trained ensemble and any trained ablations.

## Stage 7: Scoring and handover

**What we want to know.** Whether every prediction needed for calibration and evaluation exists and looks sensible.

**What happens.** The ensemble, and each ablation, is run over every calibration and test region, and the predictions are written to prediction tables. The scorer (C2) that does this does not exist in the codebase yet and must be built and tested on the Mac before this stage. If the runtime is ready, the product is also run once on a demo folder on this GPU.

**What we check.** The tables have a row for every calibration and test region. On the calibration split, higher predicted scores go with higher true errors.

**The handover.** Once this passes, the GPU is no longer needed for the experiment. The trained runs with their weights, the prediction tables, the baseline scores, the label table, the split file, the calibration and test shards, the calibration and test part of the result cache with its ledger, the stage reports, the preflight results and the logs are copied off the machine to safe storage before access ends. Calibration, bundling and evaluation continue on the CPU from these files.

The calibrated threshold belongs to the device class that produced the calibration scores: the CUDA digitizer placement and the CUDA scorer. The product run on new pages must use that same device class, so its demo run happens on this GPU before access ends. Running the product on a CPU later is possible only if the calibration pages are digitized and scored again on the CPU and the threshold is calibrated again from those scores; a bundle calibrated on CUDA must never be used on the CPU as it is.

## The stages at a glance

Machine check, then a pilot run on a small slice, then a time plan from the measurements, then the full data build, then the first model and the go/no-go decision, then the ensemble and ablations, then scoring and handover.
