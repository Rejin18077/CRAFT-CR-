# CRAFT-CR video: production script

7:00, 21 scenes, 149 animation cues, 717 spoken words in 41 lines. Timed at about 160 words a minute.

## Scene 1: Title (0:00 to 0:06, Speaker 1)

**0:00.3** This is **CRAFT-CR**: cloud removal from radar and optical images.

- `0:00.2` “CRAFT-CR” rises into place
- `0:00.5` Cloudy image fades in on the right
- `0:00.8` Green underline draws from left to right
- `0:01.1` Subtitle appears in two lines
- `0:01.8` Wipe starts: the cloudy image turns into the clear target (3 s)

*Delivery:* Start on the word CRAFT as the title lands. Calm and clear.

## Scene 2: Inputs and output (0:06 to 0:30, Speaker 1)

**0:06.4** Our model takes **two inputs** of the same place: a cloudy Sentinel-2 image with **13 spectral bands**, and a Sentinel-1 radar image with **2 channels**.

- `0:06.8` The 13-band optical stack fans out (blue)
- `0:08.2` The radar pair slides in (orange)
- `0:09.6` The CRAFT-CR box appears
- `0:09.9` Blue arrow, then orange arrow (0:10.2), connect the inputs
- `0:11.0` Green arrow leaves the model and the plus sign appears
- `0:12.0` Dashed blue line carries the cloudy image to the plus sign
- `0:13.2` Arrow to the target; the clear image fades in (0:13.6)
- `0:14.8` Equation appears: Ŷ = X + correction
- `0:15.0` Dots keep travelling along every arrow until 0:30

**0:18.8** The network predicts a **correction**, and we add that back to the cloudy input. The target is the **same 13 bands**, without the cloud.


*Delivery:* Say “13 spectral bands” as the stack fans out. Pause half a second before “The network predicts”.

*Behind it:* Residual design: the output is the cloudy image plus a learned correction. ATT-CR and CR-Former-L also add their input back.

## Scene 3: The dataset (0:30 to 0:45, Speaker 1)

**0:30.2** We use **768 triplets**: 512 to train, and 128 each to validate and test, with **no pretraining**.

- `0:30.8` 768 tiles fill in: blue training, yellow validation, green test
- `0:31.2` Training counter runs up to 512
- `0:33.2` Validation counter runs up to 128
- `0:33.8` Test counter runs up to 128
- `0:35.0` Label: “No scene appears in two splits”
- `0:35.6` Label: “No pretraining”

*Delivery:* Let the counters run. Stress “no pretraining”.

*Behind it:* The images come from a SEN12MS-CR mirror. Our training set is 0.4% of the 114,325 pairs used for the published ATT-CR.

## Scene 4: What we noticed in the data (0:45 to 1:00, Speaker 1)

**0:45.2** **Four** of the 16 training scenes supply **75 percent** of the patches, and the splits differ in brightness.

- `0:45.7` 16 bars grow, one per training scene: four of 96, four of 16, eight of 8
- `0:47.0` Yellow line marks the four tall bars: “4 of 16 scenes supply 75%”
- `0:48.2` Reflectance bars grow: 0.205, 0.135, 0.162
- `0:49.8` “The splits differ in brightness”
- `0:50.4` “No cloud masks: any cloud cue must be learned”

**0:54.0** We also use **no cloud masks**, so any cloud cue must be learned.


*Delivery:* Stress “four” and “75 percent” against the tall bars. Hand over to Speaker 2 after a short breath.

*Behind it:* A brightness shift between splits is one reason validation and test results can disagree.

*Hand over to Speaker 2*

## Scene 5: Baseline: the ATT-CR network (1:00 to 1:42, Speaker 2)

**1:00.2** Our baseline is **ATT-CR**, with the best scores in its own SEN12MS-CR comparison. Optical and radar are stacked into **15 channels**, and the first convolution mixes them.

- `1:00.8` Optical input appears, then radar (1:01.2)
- `1:02.0` Concatenate box: 15 channels, 3×3 convolution
- `1:03.0` Stage 1 (1 block, 48 channels)
- `1:04.4` Stage 2 (2 blocks, 96 channels)
- `1:05.8` Stage 3 (8 blocks, 192 channels)
- `1:07.6` Stage 4, then Stage 5 (1:09.0)
- `1:10.0` Two dashed skip connections draw across
- `1:11.4` 3×3 convolution, then the plus sign (1:12.4)
- `1:12.8` Dashed blue line brings the cloudy optical image back (2 s)
- `1:15.0` Output box: clear, 13 bands

**1:17.2** Stages **1 to 3** shrink the image and widen the features, with 1, 2 and 8 transformer blocks.

- `1:18.0` Stage 1 glows yellow
- `1:20.6` Stage 2 glows yellow
- `1:23.2` Stage 3 glows yellow
- `1:25.8` Stage 4 glows yellow

**1:26.4** Stages **4 and 5** restore the size, and skips carry fine detail.

- `1:28.4` Stage 5 glows yellow

**1:32.5** Here is **the gap**. Radar and cloudy pixels are mixed in the **first layer**, so nothing chooses between sensors.

- `1:32.5` Concatenate box glows orange; the gap appears as text

*Delivery:* Match “Stages 1 to 3” to the yellow glow. Slow down on “the gap”: it sets up the whole project.

*Behind it:* 6.94M parameters. “Best scores” refers to Table II of its paper (MAE 0.024 on full SEN12MS-CR).

## Scene 6: Inside one transformer block (1:42 to 2:04, Speaker 2)

**1:42.2** Inside each block, the input becomes a **query**, and **keys and values** at two scales.

- `1:42.6` Input X and layer norm
- `1:43.5` The path splits into three branches
- `1:43.8` Query (1×1 convolution)
- `1:44.2` Keys and values at 3×3, then 5×5 (1:44.6)
- `1:45.4` Two triangular attention boxes; the query joins by a dashed line
- `1:46.9` Project box combines the two scales
- `1:47.7` Multiply symbol appears
- `1:48.2` FSGM branch draws over the top and into the multiply symbol

**1:49.6** Those feed **triangular attention**. In parallel, the **feature selection gate** multiplies the result, to suppress cloudy features.

- `1:49.8` 1×1 convolution, then GDFN (1:50.6)
- `1:52.0` Attention boxes flash yellow until 1:57
- `1:57.0` FSGM glows green until 2:02

*Delivery:* Say “feature selection gate” as the green branch is on screen.

*Behind it:* Stage 3 of ATT-CR uses kernels 1 and 3 instead of 3 and 5. FSGM is three convolutions with LeakyReLU, and has no sigmoid.

## Scene 7: Triangular attention (2:04 to 2:28, Speaker 2)

**2:04.2** In **full attention**, every pixel looks at every other, so the cost grows with **N squared**.

- `2:04.8` Full attention grid fills cell by cell
- `2:06.6` “cost grows with N²”, then “N = 65,536 pixels” (2:07.0)
- `2:08.2` Lower triangle fills row by row (blue)
- `2:10.2` Upper triangle fills row by row (orange)

**2:11.3** ATT-CR splits the heads. **Lower** heads look at earlier pixels, and **upper** heads at later ones.

- `2:12.4` Both equations and φ(x) = ELU(x) + 1 appear
- `2:13.0` A bright row scans down both triangles until 2:28
- `2:14.0` Card: “Why triangular?”

**2:20.3** The cost becomes **linear**, and triangular maps keep **full rank**, which plain linear attention loses.


*Delivery:* Pause after “N squared”. Say “lower” and “upper” with equal weight.

*Behind it:* φ = ELU + 1 replaces softmax. Earlier and later mean the order of the flattened pixels, not time.

*Hand over to Speaker 3*

## Scene 8: The loss (2:28 to 2:42, Speaker 3)

**2:28.2** The loss is **L1**, averaged over all 13 bands. The paper shows **squared** error, but its code uses L1. There is **no** cloud-mask term.

- `2:28.6` L1 equation appears
- `2:29.0` Green bars: true values (illustration, not data)
- `2:30.0` Blue bars: predicted values
- `2:31.4` Orange lines mark each absolute error
- `2:32.4` “V marks valid pixels”, then “No cloud-mask term” (2:32.9)
- `2:33.6` Note about Eq. 21

*Delivery:* Keep this brisk. Don’t describe the bar heights as results.

*Behind it:* The training section of the paper and its released config also say L1. Our models use the same loss.

## Scene 9: Baseline results (2:42 to 3:00, Speaker 3)

**2:42.2** On our split, **CR-Former-L**, without radar, gets 0.054. **ATT-CR** gets 0.043.

- `2:42.6` Bar: cloudy input, 0.1101
- `2:43.1` Bar: CR-Former-L, 0.0540
- `2:43.6` Bar: one fixed image, 0.0494
- `2:44.1` Bar: ATT-CR, 0.0433
- `2:45.0` Note card: same setup, 12% margin, published score

**2:54.6** That is only **12 percent** better than one fixed image.


*Delivery:* Say the two numbers slowly. Short pause before “only 12 percent”.

*Behind it:* The fixed image is the training set’s median per band (test MAE 0.0494). ATT-CR loses to it on validation: 0.0522 against 0.0415.

## Scene 10: Our intuition (3:00 to 3:24, Speaker 3)

**3:00.2** Our intuition: optical carries **colour**, but fails under cloud. Radar **passes through** cloud, but has no colour.

- `3:00.4` Cloudy image appears
- `3:00.8` Left: Optical, carries colour, 13 bands, fails under cloud
- `3:02.8` Right: Radar, passes through cloud, 2 channels, no colour
- `3:03.0` A yellow line swings left and right, revealing radar under the cloud
- `3:05.2` “Keep them apart, then decide how much of each to use”

**3:11.4** So instead of mixing them at the start, we keep the two sensors **apart**, and let the network decide, **pixel by pixel**, how much of each to use.


*Delivery:* This is the core idea. Let the swiping image breathe.

*Behind it:* This is what we intended. Scene 17 shows what the trained model really does.

## Scene 11: Four versions (3:24 to 3:48, Speaker 3)

**3:24.2** **B** gives each sensor its own encoder, and concatenates. **C1** replaces that with a learned gate, G.

- `3:24.6` Card B slides up: separate encoders, concatenate
- `3:26.7` Card C1: learned gate G
- `3:28.8` Card C2, outlined in green: cloud score M
- `3:30.9` Card C3: reliability map R
- `3:31.5` Dots run through each mini-diagram
- `3:33.5` Footer: what stays fixed from B to C3

**3:34.6** **C2** adds a cloud score, M, to show the gate where cloud may be. **C3**, our first proposal, adds a reliability map, R.


*Delivery:* Say each version name as you reach its card. All four are on screen by 3:31.

*Behind it:* B 6.59M, C1 7.52M, C2 7.53M, C3 8.40M active parameters. ATT-CR to B changes several layers, so it isn’t a clean test of separate encoders.

*Hand over to Speaker 4*

## Scene 12: C2 architecture (3:48 to 4:24, Speaker 4)

**3:48.2** This is **C2**, our final model. Each sensor has its own encoder, and their features meet at **three scales**: 256, 128 and 64 pixels.

- `3:48.7` Optical input, then radar input (3:49.1)
- `3:50.0` Optical 1, 2, 3 build across (3:50.0, 3:51.1, 3:52.2)
- `3:53.6` Radar 1, 2, 3 build across (3:53.6, 3:54.5, 3:55.4)
- `3:56.0` Cloud score M appears; its dashed yellow line runs to all three fusions
- `3:58.0` Gated fusion 1, 2, 3 (3:58.0, 3:58.7, 3:59.4)
- `4:01.0` Decoder 2, then Decoder 1 (4:02.0), with skip lines
- `4:03.2` Output box
- `4:03.8` Dashed blue line adds the cloudy image back
- `4:05.0` Note: what is new, and the parameter count

**4:06.0** The **optical** encoder keeps triangular attention.

- `4:07.0` Optical path glows

**4:10.0** The **radar** encoder is light.

- `4:10.0` Radar path glows

**4:13.0** **M** scores the cloudy image.

- `4:13.0` Cloud score M glows

**4:16.0** Three **gated fusions** blend both sensors, and the decoder adds the cloudy image back.

- `4:16.0` The three fusion modules glow

*Delivery:* The four short lines follow the four glows at 4:07, 4:10, 4:13 and 4:16. Point to each if you record on camera.

*Behind it:* Optical blocks: 1, 2 and 8. Radar: one depthwise-pointwise-depthwise block per scale. Decoder width, resizing, kernels and input scaling also differ from ATT-CR.

## Scene 13: Step 1: score the cloud (4:24 to 4:38, Speaker 4)

**4:24.2** **Step one**, the cloud score. Two convolutions and a sigmoid give **one value per pixel**, learned only through the L1 loss, with **no cloud labels**.

- `4:24.8` Row 1 lights up with the equation for M
- `4:25.2` Cloudy image X appears
- `4:26.4` Yellow arrow
- `4:27.0` The real M map from the trained C2 fades in
- `4:28.4` Text: one value per pixel, no cloud labels

*Delivery:* “One value per pixel” should land as the map fades in.

*Behind it:* M = σ(Conv1×1(GELU(Conv3×3(X)))). It is resized for each scale.

## Scene 14: Step 2: align the features (4:38 to 4:46, Speaker 4)

**4:38.1** **Step two**: one-by-one convolutions project both sensors into a **shared space**.

- `4:38.0` Row 2 lights up
- `4:38.4` Optical O and radar S boxes
- `4:38.9` 1×1 convolution boxes
- `4:39.6` Aligned features õ and s̃
- `4:40.4` Text: shared feature space

*Delivery:* Short and even.

*Behind it:* Done separately at each of the three scales.

## Scene 15: Step 3: compute the gate (4:46 to 4:56, Speaker 4)

**4:46.1** **Step three**, the gate: **one weight per pixel and channel**, starting near 0.27.

- `4:46.0` Row 3 lights up
- `4:46.3` õ, s̃ and M boxes feed in
- `4:47.3` Convolution block
- `4:48.0` Stack of G maps builds up
- `4:49.0` Text: one weight per pixel and channel, starts near 0.27

*Delivery:* Say “per pixel and channel” as the stack builds.

*Behind it:* The output bias starts at −1, and σ(−1) ≈ 0.27.

## Scene 16: Step 4: blend (4:56 to 5:12, Speaker 4)

**4:56.1** **Step four**, the blend: one minus G times optical, plus G times radar. A small G keeps optical.

- `4:56.0` Row 4 lights up with the blend equation
- `4:56.4` Blue and orange bar appears with the value of G
- `4:57.5` G slides between 0 and 1; the equation updates live
- `4:58.0` Text: what G near 0 and G near 1 mean
- `5:00.0` “Loss unchanged: L1 only”

**5:06.2** C1 drops M, C3 adds R, and the loss is still L1.

- `5:10.0` The slider settles at 0.27

*Delivery:* Speak the formula in rhythm with the moving bar. The slider is an illustration.

*Behind it:* G has one value per channel, so different channels can make different choices at the same pixel.

*Hand over to Speaker 5*

## Scene 17: Looking inside the trained C2 (5:12 to 5:36, Speaker 5)

**5:12.2** We checked what the trained model **really does**. M follows brightness. But at the finest scale, the gate gives radar slightly **less** weight under cloud, not more.

- `5:12.5` Fall test image appears
- `5:13.4` Its real cloud score M
- `5:14.4` Real gate maps at 256², 128² (5:15.0) and 64² (5:15.6)
- `5:16.2` Colour scale: 0.17 less radar to 0.28 more radar
- `5:16.8` Finding 1: M follows brightness
- `5:18.6` Finding 2: G under cloud and in clear areas
- `5:20.6` Finding 3: flat radar test
- `5:22.4` Finding 4, in yellow: the conclusion
- `5:24.5` Images switch to the spring test image

**5:26.4** And replacing radar with its **flat average** barely changes the error. So the gate did **not** learn what we intended.


*Delivery:* Say this plainly and confidently. Finding this out is a strength.

*Behind it:* All 128 test images: G 0.195 under bright cloud, 0.221 in clear areas (256² scale). Lower under cloud in all 92 images with both. Flat radar: MAE 0.0389 to 0.0393. Cloud is defined by a brightness rule.

## Scene 18: Results (5:36 to 6:02, Speaker 5)

**5:36.2** We chose C2 for its **lowest validation error**. On test, it is **10 percent** below ATT-CR, and **28 percent** below CR-Former-L.

- `5:36.7` Bars grow for CR-Former-L, ATT-CR, B, C1, C2 and C3, about half a second apart
- `5:41.0` C2 row is outlined in green
- `5:42.2` −10% rises
- `5:43.2` −28% rises
- `5:44.2` 104 / 128 rises
- `5:45.4` Card with PSNR, SAM and SSIM

**5:49.2** It beats ATT-CR on **104 of 128** images. C3 **ties** it on test error, but is worse on validation.


*Delivery:* Each percentage should follow its big number on screen. Don’t hide the C3 tie.

*Behind it:* C2: val 0.0372, test 0.0389, PSNR 26.16, SAM 8.80, SSIM 0.787. C2 beats B on validation by only 0.0004.

## Scene 19: What each component changed (6:02 to 6:24, Speaker 5)

**6:02.2** What did each part change? **Encoders** helped validation but hurt test, and the **gate** did the opposite.

- `6:02.4` Centre line: lower error left, higher error right
- `6:03.0` ATT-CR to B: −0.0146 and +0.0065, “Unclear”
- `6:04.7` B to C1: +0.0043 and −0.0064, “Unproven alone”
- `6:06.4` C1 to C2: −0.0047 and −0.0045, “Keep”
- `6:08.1` C2 to C3: +0.0100 and about 0, “Drop”
- `6:10.4` The C1 to C2 row glows green

**6:11.4** Adding **M** lowered both errors, so we keep it. Adding **R** gave no gain, for 0.87 million extra parameters, so we drop it.


*Delivery:* Say “Adding M” as the green row glows.

*Behind it:* M costs about 5,700 parameters. The gate sees the same inputs as R, so R adds no new information. One seed, so small gaps may be noise.

## Scene 20: Output images (6:24 to 6:44, Speaker 5)

**6:24.2** Here are typical test images: the **cloudy input**, ATT-CR, C2, and the **clear target**.

- `6:24.2` Four cloudy images: spring, summer, fall, winter
- `6:26.6` Wipe to ATT-CR
- `6:29.6` Wipe to C2; error values appear below (6:29.8)
- `6:32.6` Wipe to the clear target

**6:33.0** C2 is better in **three of the four**. But both models leave cloud texture, and neither restores the ground under thick cloud.

- `6:33.6` Caption: C2 is better in three of four; cloud texture stays
- `6:35.5` Each scene splits into a four-image comparison

*Delivery:* Name each image as its wipe passes.

*Behind it:* Images nearest the median error in each scene. Summer is the one where ATT-CR is better: 0.0232 against 0.0242.

*Hand over to Speaker 1*

## Scene 21: Conclusion (6:44 to 7:00, Speaker 1)

**6:44.2** **C2 beats both baselines** on our test set. But it is one seed on little data, and the gate did not work as intended. **Promising, not settled**. Thank you.

- `6:44.6` Bars: CR-Former-L, ATT-CR (6:45.0), C2 (6:45.3)
- `6:45.6` “C2 beats both baselines on our test set”
- `6:46.1` Three short findings appear
- `6:47.0` Limits panel, then its three lines (6:47.3 to 6:48.3)
- `6:49.4` Next steps
- `6:55.5` “Thank you”
- `6:59.4` Fade to black

*Delivery:* Finish by 6:59, before the fade.

*Behind it:* Two CR-Former-L runs (GPU and CPU) differed by 0.0063 on test, more than C2’s 0.0044 lead over ATT-CR.

## If you are asked in the Q&A

**Is C2 really better?** It has the lowest validation error, and a test MAE 10% below ATT-CR. C3 ties it on test MAE. But it is one seed, and two CR-Former-L runs differed by 0.0063, more than C2’s 0.0044 lead over ATT-CR.

**Does the gate use radar under cloud?** No. At the finest scale it averages 0.195 under bright cloud and 0.221 in clear areas. Only the coarsest scale is slightly higher under cloud, 0.265 against 0.262.

**Does C2 need radar?** Its fine detail barely matters. With each image’s radar replaced by its flat average, test MAE goes from 0.0389 to 0.0393.

**Then why is C2 better?** We can’t attribute the gain to the gate choosing radar. Separating the cause needs more seeds and a version trained without radar.

**Is M a cloud detector?** Not verified. It has no cloud labels, and it mostly follows brightness (correlation 0.94).

**Why drop R if C3 has a higher PSNR?** C3’s test PSNR is 0.13 dB higher, but its MAE is tied, its SAM and SSIM are slightly worse, and its validation error is higher. We chose on validation.

**Why is the published ATT-CR score, 0.024, so much lower?** It used 114,325 training pairs and a different test set. Ours used 512, so they are not comparable.

**Did you use a cloud-mask loss?** No. All models use L1 only.
