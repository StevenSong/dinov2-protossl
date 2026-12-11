# ProtoSSL dev runs, rounds 1-11 (2026-12-01 .. 12-11)

Short single-GPU arms run from the dev container on GPU leases, plus the probes and checks around the two full runs
(31321, 31391). They lived in the gitignored `temp/dev-runs/` and were deleted on 2026-12-09. The raw records were kept
in `dev-runs-archive-2026-12-09.tar.zst`: every launch / chain script, `config.yaml`, `training_metrics.json`, stdout log,
probe JSON / text report, the ad-hoc dev tools, the uncommitted round 7 patches, and the converted RAD-DINO weights
(`round7/external/rad-dino.pth`, sha256 7f4058e7...c984). Archive sha256:
a560859a6c4c6090a16e29229f45dbcf8e6caee0134668b1b14fca3566eae153.
Checkpoints, feature caches and image caches were not kept (see "Not kept" at the end). Rounds 10-11 and the 31982
probes ran after that cleanup; their records are still only in `temp/dev-runs/{round10,round11,usage-12-10}` (not archived).

Numbers are macro AUROC on the test split unless stated. Runs are named by their directory: `round<N>/<arm>`.

## Common setup

- **Dev arm:** 1 GPU x 80 images, epoch length 100, `mcr` data (rounds 7+: `data_manifest=mcr-v2`), teacher checkpoint
  every 500 (rounds 1-5) or 1,000 iterations (rounds 6+). Rounds 1-5 ran 3,000 iterations at the 1-GPU sqrt-scaled lr.
  Rounds 6-9 ran 8,000 iterations at 31321's peak lr 7.9e-4 (`base_lr` 2.8284e-3) with flat schedules (`min_lr` 7.906e-4,
  momentum 0.992, wd 0.04).
- **Code:** each round ran from a frozen worktree at a commit (archive `dev-runs/SOURCES.txt`). All are commits on this
  branch. `round7/src` and `round7/src3` had uncommitted edits that later landed as b14de85 / 0b507a4; their diffs are in the
  archive.
- **Probes:**
  - CheXpert+ report labels (`protossl_rad.tools.linear_probe`, f466891 / 3fffbcb). This is a pretraining source, so it
    is only a coarse check.
  - BRAX full (`round7/brax_probe.py`): brax-v1 chexpert14, C=5e-4, cls+mean / bank features. subtle5 = Opacity, Lesion,
    Atelectasis, Effusion, Fracture.
  - VinDr (`round8/vindr_probe.py`, needs protossl-rad 99051ad for the VinDr dataset class): overlap = the 14 SupProto
    labels, non-overlap = the rest. From round 8 on, **bank on vindr-overlap is the target metric**, with
    vindr-non-overlap as the guard.
  - Bank usage (`protossl_rad.tools.prototype_usage`, 89a87ff): 4,500 frontal train images, 1,500 per source. Reports
    winners, effective number, source MI excess over a shuffled baseline, and subprototype stats.
- **Noise:** replicate arms differ by ~0.003-0.005 on CheXpert+ and ~0.01-0.02 on BRAX / VinDr. Bootstrap CIs cover test
  sampling only.

## Full runs (context)

| run | setup | result |
|---|---|---|
| 31299 | 2x4, dab18f9 | NaN at ~2.7k; the backbone collapsed to one token vector (fixed by logit_scale 3.7, token KoLeo 0.1, drop path 0) |
| 31321 | 2x4, batch 640, f0a95f3, softmax centering | stopped at ~37.6k. Only 89/2,048 winners, source MI 0.85/1.10 nats (shortcut), subprototypes merged (within-cos 0.98). CheXpert+ CLS 0.803 / cls+mean 0.808 |
| 31391 | 1x4, batch 320, 50 ep = 78.4k it, 33005cc, per-source SK, temp 0.01, subprototype cap 0.9 | finished 12-04. 1,761 winners, MI excess 0.04, own-match 0.29. CheXpert+ cls 0.755 < init 0.769, cls+mean 0.798. BRAX cls+mean 0.780, bank ~0.766. VinDr overlap bank 0.824, cls+mean 0.853 |
| 31982 | 8x40 (nvl03 + nvl04), batch 320, 76,750 it, d8f4c42 = E (CLS head + patch iBOT head) | finished 12-11 00:22 UTC, export `v2-31982` (= `latest`). VinDr bank 0.848 overlap / 0.892 non-overlap (best yet), BRAX bank 0.767. See "Full run 31982" |

Reference points:

| model | VinDr overlap bank / cls+mean | VinDr non-overlap bank / cls+mean |
|---|---|---|
| ImageNet DINOv2 init | - / 0.834 | - / 0.852 |
| 31391 | 0.824 / 0.853 | 0.857 / 0.878 |
| 31982 | 0.848 / 0.821 | 0.892 / 0.888 |
| RAD-DINO | - / 0.927 | - / 0.927 |
| SupProto MCR | 0.943 / 0.939 | 0.917 / 0.915 |

- **BRAX cls+mean:** init 0.744, RAD-DINO 0.806 (RAD-DINO trained on BRAX, so this is optimistic), SupProto 0.849.
- **BRAX bank:** 31391 0.766, 31982 0.767, SupProto 0.863.
- Sources: VinDr from `round8/vindr_step0.json` (archive) and `round11/vindr_31982.json`. BRAX references from round 7
  (fixed C).
- **31391 data budget:** BRAX test cls+mean was 0.771 at 10M images seen and 0.780 at 25M. subtle5 stayed flat at ~0.752
  from 0.64M to 25M (init 0.762), so training longer is a poor lever.

## Round 1-4: centering, the source shortcut (3k iterations)

Question: does Sinkhorn-Knopp (SK) centering fix 31321's low bank usage and the source shortcut? (Code 6b263ec log-space
SK, 5765c44 delayed SK start.)

| arm | centering / teacher temp | winners @2999 | MI excess | CheXpert+ CLS / cls+mean |
|---|---|---|---|---|
| round1/control | softmax, 0.04 schedule | 94 | 0.45 | 0.760 / 0.777 |
| round1/sk | global SK from 0 (upstream SK code) | ~uniform | - | 0.735 |
| round2/sk_t04 | global SK, fixed 0.04 | barely learns | - | 0.744 |
| round2/sk_t02 | global SK, fixed 0.02 | 1,605 | 0.49 | 0.767 / 0.781 |
| round3/dsk_global | global SK from 1k, control temps | 928 | 0.46 | 0.746 |
| round3/per_source_t02 | per-source SK, fixed 0.02 | 1,669 | 0.09 | 0.756 / 0.774 |
| round4/dpsk_t02 | per-source SK from 1k, 0.04->0.02 | 1,568 (collapsed to 48 in its softmax phase) | 0.12 | 0.764 / 0.780 |
| round4/per_source_t01 | per-source SK, fixed 0.01 | 1,633 | 0.08 | 0.765 / 0.779 |

- Per-source SK nearly removes the shortcut and fixes usage. Fixed temp 0.01 became the full-run setting.
- Global SK at temp >= 0.04 gives near-uniform targets and degrades features.
- Compare MI minus shuffled, not raw MI: the shuffled MI is 0.43-0.45 for SK runs because of finite sampling.
- Raw losses are not comparable across centering methods or temperatures (the CE includes the target entropy).
- No 3k-iteration arm beat the ImageNet init on CheXpert+.

## Round 5-6: subprototype hinge (`proto.subprototype_max_cos`)

- **Round 5 (3k, cap 0.72 / 0.75):** the mechanics work. Cap 0.72 engages and holds the closest pair at 0.719. The probe is
  identical to the reference (0.765 x3), and own-match is unchanged (0.39). The hinge doesn't make subprototypes more
  distinct.
- **Round 6 (8k, none vs cap 0.9):** the hinge never fired (max pair 0.887), so the two arms are replicates. CheXpert+ CLS
  0.770 vs 0.768 = the noise scale. Under per-source SK, merging is slower than in 31321 but real: mean pair 0.74 -> 0.81
  at 8k, ~0.9 projected by ~15k. So cap 0.9 went into 31391 (33005cc). `round6/hinge_c09` = the baseline config of later
  rounds.

## Round 7: improve the backbone (projector after the bank, extra heads)

Code 72fc6a5 / b14de85 (`proto.projector`, `cls_head`, `patch_ibot_head`), 0b507a4 (`proto.head_teacher_temp`). Heads
have 16,384 outputs (65,536 OOMs at 80/GPU).

BRAX test numbers below are cls+mean macro / subtle5, then bank macro:

| arm | config | BRAX @8k | usage |
|---|---|---|---|
| baseline | round6/hinge_c09 | 0.768 / 0.752, bank 0.747 | 1,713 winners |
| A | projector after the bank | 0.733 / 0.719, bank 0.710 | 729 (eff 100) |
| B | A + CLS head + CLS KoLeo | NaN at ~6.2k; @6k 0.755, bank 0.742 | 125 (eff 14) |
| D | B + patch iBOT head | 0.750 / 0.751, bank 0.745 | 98 (eff 22) |
| Y | plain DINOv2 heads, lr 7.9e-4 | NaN at ~4.1k | - |
| E (7b, 2x40) | baseline + CLS head + patch iBOT head, head temps 0.04->0.07 | backbone = baseline; bank 0.774/0.770/0.767/0.768 at 2k..8k (+0.02 at every ckpt) | 1,684 |
| Y2 (7b) | plain heads, lr 3.95e-4 | 0.750 -> 0.731, ends below init | - |

- A projector after the bank lets the bank collapse: the bank no longer has to carry the target. Dropped.
- E's bank gain is real (val and test, all label groups).
- Plain DINOv2 heads at batch 80 / 8k don't beat the prototype head, so the head isn't what limits the backbone at this
  scale.
- **C sweep (`round7/c_sweep.py`):** fixed C=5e-4 is near-optimal for every model. With val-picked C: 31391 bank 0.770,
  E bank 0.775, SupProto latent bank 0.860. The ~0.09 bank gap to SupProto is not a probe artifact.
- **External encoders on BRAX (cls+mean, fixed C / val-picked C):** rad-dino 0.806 / 0.811, rad-dino-maira-2 0.792 / 0.805.
  The HF -> dinov2 key conversion of both is in the archive (`round7/external/*.pth`). It was verified exact against
  `backbone_compatible`, but the conversion script itself was not kept.
- The user's goal is the **ProtoSSL vs SupProto bank gap**. Backbone numbers are diagnostic only.

## Round 8: early backbone damage (H1) and the image-level term (H2), on E

Code a58e227 (`optim.freeze_backbone_epochs`, `proto.image_loss_weight`, `image_standardize`, `projector=image`,
activation KoLeo), 451aa96 (`proto.image_target_entropy`), c9089c2 (`proto.image_loss=correlation`).

| arm | change vs E | VinDr overlap bank @7999 | non-overlap bank | BRAX bank |
|---|---|---|---|---|
| E1 | none (E at 1x80) | 0.797 | 0.836 | 0.756 |
| W1 | backbone frozen 2.7k it, bank not frozen | **0.840 @1999 (backbone = init)**, 0.811 @3999; NaN twice (~4.3k, ~4.5k after resume) | - | 0.772 @3999 |
| N2 | image_loss_weight 0 | 0.814 | 0.860 | 0.760 |
| S3c | image_standardize + image_loss=correlation | 0.805 | **0.878** | 0.767 |
| P4 | projector=image + activation KoLeo 0.1 | 0.789 | 0.849 | 0.739 |

- Aborted S3 variants (in the archive):
  - Fixed-temperature standardized targets sharpened to batch perplexity ~130.
  - `image_target_entropy` 5.5 spiked (temp 0.47 -> 3.4).
- No arm beats 31391's bank on overlap (0.824). Every arm's cls+mean overlap is below init (0.834): ProtoSSL training hurts
  overlap backbone features in the first 8k.
- **kNN on the standardized bank vector** (k=50, overlap / non-overlap): SupProto 0.894 / 0.871, 31391 0.700 / 0.781, arms
  0.68-0.71 / 0.75-0.80. S3c is the only arm that moved (non-overlap).
  - Masking each image's top 12/47/200 prototypes costs ~nothing in every model: the information is spread over the
    graded rest.
  - The overlap ceiling (~0.70 vs 0.89) holds regardless of how the vector is read, so the limit is in the parts /
    backbone.

## Round 9: RAD-DINO's drop path (`student.drop_path_rate`)

Code c9089c2. All runs since f0a95f3 had used drop path 0.

| arm | VinDr overlap cls+mean / bank | VinDr non-overlap cls+mean / bank | BRAX cls+mean / bank |
|---|---|---|---|
| E1 (dp 0, round 8) | 0.806-0.825 / 0.797-0.808 | 0.869-0.881 / 0.836-0.857 | 0.762-0.768 / 0.754-0.768 |
| Edp10 | 0.799-0.816 / 0.787-0.798 | 0.821-0.858 / 0.809-0.821 | 0.756-0.773 / 0.765-0.768 |
| S3cdp30 | 0.742-0.771 / 0.746-0.759 | 0.749-0.809 / 0.768-0.788 | 0.731-0.747 / 0.720-0.744 |
| Edp30 | 0.669-0.696 / 0.656-0.683 (NaN at ~4.25k) | - | - |
| Y2dp30 | 0.53-0.59 (losses stuck at their init value all run) | - | - |

Ranges are over checkpoints 1999-7999.

- Drop path never helps at 1x80. 0.1 is neutral to slightly worse, 0.3 wrecks the backbone within 2k iterations.
- Not a probe artifact: the probe loads the teacher into a ViT without drop path.

## RAD-DINO pipeline check (`rad-dino-check/`, code 694d11a)

- **Step 0:** the released backbone + DINO/iBOT head (`student.pretrained_head_weights`) on MCR in our trainer. Batch 20
  x 30, losses global / local / iBOT:

  | setup | global | local | iBOT |
  |---|---|---|---|
  | CXR normalization | 0.155 | 1.53 | 0.61 |
  | ImageNet normalization | 0.158 | 1.56 | 0.61 |
  | random head | 1.21 | 9.69 | 2.73 |
  | ImageNet init + random head | 1.25 | 10.03 | 2.82 |

  Uniform CE is 11.09. Normalization barely matters.
- **Step B** (`run_continue.sh`): RAD-DINO's objective continued for 2k iterations at 1x40. Plain heads, EMA centering,
  drop path 0.3, KoLeo 0.1, peak lr 1.98e-4, teacher temp 0.07. Stable: local 1.59 -> 1.23, global 0.12 -> 0.13, iBOT
  0.58 -> 0.61. So our data pipeline matches RAD-DINO's.
- Step B's checkpoints were never probed, and they were deleted with temp/.
- **Batch-size dependence:** with per-source SK at temp 0.01 x logit_scale 3.7, the per-image target entropy is set by
  the batch: 80 -> ~58 effective prototypes, 320 -> ~18, 640 -> ~11. Dev arms at 1x80 train ~3x softer image targets than
  the 1x4 full runs, so round 5-9 conclusions about image-level targets may not transfer to full scale.

## Round 10: token rank (D1), gradient density (D2), arms A / D / AD / B (`round10/`, code c710eea)

Diagnostics first (no training). `round10/token_diag.py`: 832 random BRAX test images at 518, each model's
preprocessing. Tokens = the bank's input (final-norm patch tokens minus CLS). pr = participation ratio,
er = entropy effective rank.

**D1 token rank:**

| model | pooled tokens pr / er | within image pr | image cls+mean pr / er | token alignment |
|---|---|---|---|---|
| ImageNet init | 18.5 / 59.9 | 13.1 | 14.6 / 48.6 | 0.76 |
| 31391 | 500.5 / 611.6 | 267.4 | 14.1 / 30.3 | 0.29 |
| RAD-DINO | 106.3 / 248.4 | 26.3 | 87.7 / 201.0 | 0.69 |
| SupProto 31564 (pre-push) | 9.5 / 26.7 | 3.0 | 10.0 / 21.8 | 0.98 |

The "collapse lands on the tokens" hypothesis predicted 31391 below init and SupProto; it is the opposite. 31391's
bank input is spread over hundreds of dimensions, even within one image. SupProto's is low-dimensional and nearly
aligned within each image, and RAD-DINO's sits in between. 31391's image-level features don't gain rank over init.

**D2 gradient density** (image-level bank loss, gradient w.r.t. the student tokens; teacher = center crop,
student = random resized crop at scale 0.5-1; Sinkhorn-Knopp over 208 rows at 0.01 x 3.7, student temp 0.1;
"uniform" = the same weight on every prototype, standing in for SupProto's class-connected BCE):

| bank | loss | tokens holding 90% of grad mass | effective tokens | effective prototypes |
|---|---|---|---|---|
| 31391 | DINO cross-entropy | 9% | 5% | 36 |
| 31391 | correlation | 67% | 49% | 1,291 |
| 31391 | uniform | 71% | 50% | 2,048 |
| SupProto | DINO cross-entropy | 6% | 3% | 21 |
| SupProto | correlation | 61% | 51% | 1,251 |
| SupProto | uniform | 69% | 65% | 2,058 |

The sharp cross-entropy concentrates the backbone's gradient on ~5-9% of the tokens through ~20-36 prototypes, on
either bank. The correlation loss is close to the dense readout. ("tokens with nonzero gradient" is ~0.9-1.0 for
every loss: softmax gradients are never exactly zero, so that metric was dropped.)

**Arms (8k, 1x80, round 6-9 schedule, `round10/arms.sh`, code c710eea).** Every arm is on E1 (round 8):

- **A:** points 1-3 and D2. Both bank terms become correlations of standardized activation vectors:
  `proto.image_standardize`, `image_loss=correlation` and `patch_loss=correlation`. The bank has no Sinkhorn-Knopp.
- **D:** D1. No token KoLeo, as in SupProto.
- **AD:** A and D together.
- **B:** point 4. No bank iBOT term (`bank_ibot_loss_weight=0`), as in SupProto. This also halves the total
  patch-level loss weight, so it is confounded.

Results are test macro. Round 8's E1 @7999 is the reference: VinDr overlap bank 0.797, non-overlap bank 0.836,
overlap cls+mean 0.825, BRAX bank 0.756, BRAX cls+mean 0.768.

| arm | VinDr overlap bank 2k / 4k / 6k / 8k | non-overlap bank @8k | overlap cls+mean @8k | BRAX bank / cls+mean @8k | winners / batch @7.5k |
|---|---|---|---|---|---|
| A | 0.779 / 0.761 / 0.774 / 0.770 | 0.834 | 0.815 | 0.746 / 0.766 | 27 |
| D | 0.765 / 0.776 / 0.775 / 0.782 | 0.813 | 0.802 | 0.760 / 0.769 | 129 |
| AD | 0.773 / 0.767 / 0.781 / 0.808 | 0.815 | 0.822 | 0.743 / 0.786 | 27 |
| B | 0.771 / 0.757 / 0.765 / 0.766 | 0.813 | 0.798 | 0.752 / 0.755 | 143 |

- **No arm beats E1 on the target.** AD @7999 (0.808) is at the top of E1's range.
  - AD's bank was flat before that: 0.777 @999, 0.762 @2999. 4999 and 6999 were not probed, so the rise rests on one
    checkpoint.
  - AD's backbone rises steadily, the only arm to do so: BRAX cls+mean 0.744 to 0.786 (above E1), VinDr overlap
    cls+mean 0.783 to 0.822.
- **Every arm is below E1 on the guard** (non-overlap bank), by 0.002-0.023.
- **The correlation losses (A, AD) cut bank usage about 5x** (27 winners per batch vs 129-143). AD's tokens align to
  0.98 by 3.5k (SupProto's are 0.98) without collapsing: the CLS head's global loss stays around 0.5.
- **D:** dropping the token KoLeo makes patch targets much easier (patch iBOT loss 0.44 vs E1's 1.89 at 7.4k). The bank
  is unchanged.
- **B:** without the bank iBOT term the bank is worse on VinDr (-0.03 overlap, -0.02 non-overlap). Point 4 is
  deprioritized.
- **Check:** the step-0 re-probe on the rebuilt caches reproduces round 8 exactly (31391 overlap bank 0.824, init
  overlap cls+mean 0.834).
- **Open: same-code E1 control.** Every arm, B included, starts ~0.03 below E1 @1999 (0.806). The resolved configs equal
  E1's plus the new keys at defaults. An E1 replicate on c710eea was stopped after 8 min when the lease went to the full
  run.
- **Decision:** the full ProtoSSL MCR run uses E (d8f4c42): job 31982, 8 GPUs x 40 on nvl03 + nvl04, global batch 320.
  The smoke ran at 1.17 s/it at 40 per GPU; the full run logged 1.19 s/it at step 10.

## Full run 31982: ProtoSSL MCR with E (`round11/`, export `v2-31982`)

Config d8f4c42 (= round 7b E: CLS head + patch iBOT head, no projector), 8 GPUs x 40 on nvl03 + nvl04, 76,750
iterations, 20.7 h at 0.97 s/it. Started 12-10 03:40 UTC, finished cleanly 12-11 00:22 UTC. Probed by
`round11/chain.sh` (GPU) and `round11/paired_final.sh` (CPU). The 46049 mid-run export was probed on CPU on 12-10.

Comparison on the target metric (bank), test macro, fixed C=5e-4:

| model | VinDr overlap | VinDr non-overlap | BRAX |
|---|---|---|---|
| ProtoSSL MCR bank (31982 final) | 0.848 | 0.892 | 0.767 |
| ProtoSSL MCR bank (31391, previous) | 0.824 | 0.857 | 0.766 |
| SupProto MCR bank | 0.943 | 0.917 | 0.863 |
| RAD-DINO cls+mean | 0.927 | 0.927 | 0.806 |

31982's cls+mean: 0.821 / 0.888 / 0.750.

Paired patient bootstrap (`round11/paired.py`, 2,000 resamples, same test images; `paired_31982_final.json`), diff
[95% CI]:

| pair | VinDr overlap | VinDr non-overlap | BRAX |
|---|---|---|---|
| bank: 31982 - 31391 | +0.024 [+0.015, +0.033] | +0.035 [+0.019, +0.054] | +0.000 [-0.010, +0.012] |
| bank: 31982 final - 31982@46049 | +0.008 [+0.003, +0.012] | +0.002 [-0.004, +0.006] | +0.002 [-0.002, +0.005] |
| 31982: bank - own cls+mean | +0.027 [+0.017, +0.037] | +0.004 [-0.002, +0.011] | +0.017 [-0.001, +0.042] |
| cls+mean: 31982 - 31391 | -0.032 [-0.043, -0.021] | +0.010 [-0.004, +0.027] | -0.030 [-0.064, -0.010] |
| cls+mean: 31982 - init | -0.013 [-0.030, +0.005] | +0.036 [+0.014, +0.059] | +0.006 [-0.024, +0.033] |

Prototype usage (`prototype_usage`, `round11/usage_31982.json`; SupProto 31564 from `usage-12-10/` for scale):

| | winners (effective) | source MI / shuffled (nats) | within-cos | matched similarity | own-match (chance 0.25) |
|---|---|---|---|---|---|
| 31982 | 1,751 (1,492) | 0.507 / 0.473 | 0.85 | 0.33 | 0.37 |
| SupProto 31564 | 14 (4.8) | 0.104 / 0.003 | 0.71 | 0.64 | 0.25 |

- **Best ProtoSSL bank so far.** It beats 31391 on both VinDr label groups and ties it on BRAX. It was still
  improving on VinDr overlap over the last 30k iterations. It is the first ProtoSSL run whose bank beats its own cls+mean
  on VinDr overlap (already true at 46049).
- **The gap to SupProto remains:** -0.095 VinDr overlap, -0.025 non-overlap (close to the unpaired noise:
  each model's CI is about +/-0.016), -0.096 BRAX.
  SupProto trains on the overlap labels, so non-overlap is where the self-supervised bank should come closest.
- The backbone (cls+mean) fell vs 31391 on overlap-type labels (VinDr overlap, BRAX). This is a diagnostic, not a target:
  the bank is the objective.
- RAD-DINO comparisons are unpaired (its features are not in the round 11 cache).

## Round 11: ProtoViT's cluster term (`round11/`, code 11b960a)

Question: SupProto trains with ProtoViT's cluster term (clst, weight 0.8), which pulls each class's prototypes onto real
tokens: its matched similarity is 0.64, 31982's 0.33. Does a self-supervised analogue close the bank gap?
`proto.cluster_loss_weight` (0 = off): the label is the argmax of the student global crop's image-level target, and the
loss is -w x the mean best-subprototype similarity for that prototype. `diag_cluster_similarity` is logged in every arm.

Arms: 8k, 1 x 80, the round 6-10 schedule, on E1: E1c (same-code control, the one round 10 lacked), C02 / C08 / C32
(weight 0.2 / 0.8 / 3.2). Lease 32007 (nvl03, 4 GPUs). All four ran to 7999 without NaNs.

| arm | VinDr overlap bank 2k / 4k / 6k / 8k | non-overlap bank @8k | BRAX bank @8k | overlap cls+mean @8k | cluster sim @8k | winners | own-match |
|---|---|---|---|---|---|---|---|
| E1c | 0.811 / 0.808 / 0.798 / 0.801 | 0.838 | 0.760 | 0.825 | 0.30 | 1,671 | 0.44 |
| C02 | 0.810 / 0.809 / 0.803 / 0.792 | 0.831 | 0.753 | 0.837 | 0.53 | 1,690 | 0.36 |
| C08 | 0.789 / 0.771 / 0.771 / 0.778 | 0.797 | 0.755 | 0.820 | 0.77 | 1,664 | 0.48 |
| C32 | 0.799 / 0.762 / 0.756 / 0.757 | 0.782 | 0.751 | 0.820 | 0.93 | 1,617 | 0.35 |

- **The term works mechanically.** Matched similarity rises with the weight (C08 reaches SupProto's level).
- **It hurts the bank, more the heavier it is weighted,** on both VinDr label groups. For C32 the gap to E1c widens
  over training (-0.012 @2k, -0.044 @8k). C02 equals E1c until 4k and falls behind after.
- The backbone (cls+mean) is unchanged across arms.
- **E1c reproduces round 8's E1** (overlap bank 0.801 vs 0.797 @7999), so round 10's ~0.03 early deficit was not caused by
  the new code at its default settings.
- **Decision:** the cluster term is rejected. Pulling prototypes closer to real tokens does not close the gap to
  SupProto, at least within 8k iterations.

## External SSL encoders (`external/`, 2026-12-11)

Question: does any public self-supervised CXR encoder probe better than SupProto MCR? Each model gets the feature
extraction its authors recommend. The probe is ours for every model: VinDr + BRAX, C=5e-4, test macro AUROC.
`external/external_probe.py` holds one adapter per model. The control is RAD-DINO through the same script, which
reproduces round 8's numbers exactly (VinDr 0.927 / 0.927, BRAX 0.806).

| model | features (authors') | VinDr overlap | VinDr non-overlap | BRAX |
|---|---|---|---|---|
| SupProto MCR (round 8) | bank / cls+mean | 0.943 / 0.939 | 0.917 / 0.915 | - / 0.849 |
| RAD-DINO | cls+mean (ours) / cls (model card `pooler_output`) | 0.927 / 0.924 | 0.927 / 0.928 | 0.806 / 0.812 |
| RadJEPA (HF b344f9f, `encoder`) | mean final-norm token, 224, ImageNet norm | 0.617 | 0.674 | 0.661 |
| EVA-X-B (HF MapleF/eva_x 35ddcd6) | fc_norm(mean token), Resize 256 bicubic + crop 224, their mean/std | 0.912 | 0.914 | 0.804 |
| CheXFound ViT-L/16 (Drive `teacher_checkpoint.pth`, sha256 839de84b...0909) | final-norm CLS of last 4 blocks, 512 bicubic, per-image min-max + ImageNet norm | 0.888 | 0.911 | 0.798 |
| RayDINO ViT-L/16 (Meta form, `xray_dino_vitl16_pretrained-ad31c2b0.pth`) | mean final-norm patch token (paper: average pooling) / cls+mean, 512, ImageNet norm | 0.884 / 0.898 | 0.908 / 0.913 | 0.794 / 0.803 |

- **RadJEPA:**
  - Config sweep: {224, 518} x {ImageNet, CXR} normalization all land at 0.62-0.64 / 0.64-0.68 / 0.66-0.68.
  - The adapter matches the HF `modeling_radjepa.py` forward exactly (max diff 0). `target_encoder` is about the same
    as `encoder` (mean abs weight diff 3e-5).
  - Within-image token cosine is about 0.9 in blocks 7-12.
  - This is nowhere near the paper's claim (VinDr AUPRC 55.2 > RAD-DINO 52.8). The released checkpoint
    (epoch 300, batch 128, world size 1; its card is RAD-DINO's card copied) is probably not the one evaluated.
    Dropped.
- **EVA-X-B:**
  - Trained 600 epochs of MIM on MIMIC + CheXpert + NIH (520k images, no BRAX / VinDr / PadChest).
  - Its MIM target is MGCA-ViT-B/16, an image-report contrastive model, so EVA-X is not text-free.
  - The authors' recipe lands just under RAD-DINO on all three tests (-0.015 / -0.013 / -0.002).
- **CheXFound:**
  - The features are what their linear eval defaults to and selects (`results_eval_linear.json`: `blocks=4:avgpool=False`).
  - The Drive files are dated 2024-12-16, before arXiv v1. That suggests the CXR-1M model, whose corpus (v1 Table I) includes
    all 18k VinDr-CXR images and BRAX. v2 retrains without VinDr.
  - Even with possible unlabelled VinDr exposure, it is below RAD-DINO everywhere.
- **RayDINO:**
  - The paper's frozen protocol trains a decoder (linear or 2-layer MLP) on attentive or average pooling, with a
    156-config grid. Average pooling is the option a linear probe can take.
  - Pretrained on CheXpert / MIMIC / NIH / PadChest only, so VinDr and BRAX are clean.
  - Below RAD-DINO everywhere. An attentive pooling head might do better, but that is not our probe.
- **RAD-DINO is the best public SSL encoder on our tests, and none beats SupProto MCR on overlap or BRAX.**

## Gotchas found along the way

- `train.py` resume fails under torch >= 2.6 `weights_only` (numpy scalars in our checkpoints). The workaround is
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. Not fixed in the repo.
- NaNs at 1x80 with lr 7.9e-4 came with no drift in the logged metrics beforehand: Y, B, W1 (twice), Edp30.
- torchrun puts the trainers in their own session. To stop an arm, kill the `with-gpu.sh` session and the trainer's
  session.
- Anything that must outlive a Claude session needs `setsid nohup`.
- Several arms sharing a node: pin `train.num_workers`. `smoke_train.sh` sizes workers from `nproc`, so 4 arms on a
  64-CPU quarter (62 workers each) overflow the 64 GB `/dev/shm` (DataLoader Bus error, round 11's first launch).
- The probe scripts in `round10/`, `round11/` need `PROTOSSL_RAD_CACHE_DIR` pointing at the dev image cache
  (`temp/dev-runs/round10/cache-rad`), otherwise they look in `~/.cache/protossl-rad` and fail.
- Exports of runs without a bank (`proto.enabled=false`: Y, Y2, RAD-DINO step B) fail at the end of `smoke_train.sh` by
  design.

## Not kept (regenerable)

| what | size | how to regenerate |
|---|---|---|
| Resume checkpoints (`model_*.pth`) | 277 GB | rerun the arm |
| Teacher checkpoints at every eval (incl. W1@1999 and RAD-DINO step B) | 104 GB | rerun the arm from its commit + `config.yaml` |
| Exports | 23 GB | rerun the arm. 31391's mid-run exports are in `protossl-dino-shared/archive/probe/exports` |
| Pixel / feature caches | 43 GB | rebuilt by the probes |
| BRAX + VinDr image caches (`temp/cache-rad`) | 4.7 GB | `round7/build_brax_cache.py`, `round8/build_vindr_cache.py` |
