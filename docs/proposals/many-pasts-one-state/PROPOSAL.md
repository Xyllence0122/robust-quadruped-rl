# Many Pasts, One State

### Counterfactual History Splicing: teaching robot policies to remember what matters and forget how they got there

**Author:** Chao Lin (Max) Chen, Department of Intelligent Automation Engineering, National Taipei University of Technology
**Draft:** 2027-01-03. **Status:** research proposal. No experiments have been run yet, and every result below is a hypothesis.

---

## TL;DR

Many robot tasks need memory: which drawer hid the keys, how many scoops are done, which tray a block came from.
Today's best imitation-learning policies mostly don't use memory. When researchers give them a long history, they often
get **worse**. Recent evidence points to one cause. The space of possible histories is huge, and demonstrations cover
only a tiny part of it, so the policy learns *incidental* features of the training histories (timing, path, speed)
instead of the *task state* those histories imply.

Most current fixes change the **model**: bigger memory modules, VLM-picked keyframes, or symbolic memory written by a
coding agent. I propose to change the **data**. If the correct action depends on the past only through a compact task
state *z*, then many different pasts with the same *z* are all valid training histories for the same action label.
I will build them by **splicing** segments from different demonstrations that share the same task state, in the
frozen-encoder latent space and at training time only. A second objective trains on **aliased pairs**: the same-looking
present with different task states, which must give different actions. Together they turn a recent *evaluation* idea,
counterfactual memory audits, into a *training signal*.

The method adds no inference cost, needs no VLM at deployment, and can be plugged into any history-conditioned
policy. In my literature search (Section 12) I did not find anyone who trains memory policies on cross-demonstration
spliced histories. That search is not proof that nobody has.

---

## 1. The problem: robotics has its own "RNN moment"

Before the Transformer, recurrent networks had trouble using distant context: information from far back in the
sequence faded or became unusable, so models in practice relied on nearby tokens. Robot imitation learning has a
structurally similar failure today, with a different cause.

- **The best policies are nearly memoryless.** Most high-performing visuomotor policies condition on the current
  frame or a very short window, as BPP [(Sobol Mark 2026)](https://doi.org/10.48550/arXiv.2602.15010) points out.
- **Adding history often hurts.** In BPP's real-robot experiments, naively history-conditioned policies scored below
  current-observation-only policies on two of four tasks (Drawer Search dropped from 11.1% to 0%).
- **Regularization doesn't fix it.** BPP added an oracle task-state prediction loss. It improved in-distribution state
  accuracy, but during deployment state accuracy fell from 86% to 18% and success from 56% to 19%. The authors
  conclude that the central problem is **coverage over histories**, which loss changes don't address.
- **Memory learns a clock instead of events.** C. Zhang et al.
  [(2026)](https://doi.org/10.48550/arXiv.2611.14488) showed that released memory-augmented VLAs on RoboMME
  read elapsed time as task progress. In demonstrations, elapsed time alone predicts the repetition count with 89%
  (PickXtimes) and 80% (SwingXtimes) accuracy. Two injected 5-second pauses cut the strongest released policy from 47
  to 16 successes out of 50. Training with pause augmentation did **not** remove the failure.
- **Memory changes the action without picking the right branch.** The Counterfactual Memory Audit
  [(J. Zhang 2026)](https://doi.org/10.48550/arXiv.2609.27247) built history pairs that reconverge to an identical
  present. On a later "Swap" decision, memory changed the action in every pair, yet the branch choice was at chance
  (faithfulness 0). On a dual-arm PiPER, only 6 of 32 Put-Back executions picked the correct target.
- **The opposite failure exists too.** Diffusion policies can *under*-use the past: Torne et al.
  [(2025)](https://doi.org/10.48550/arXiv.2505.09561) found they fail to capture the dependence between past and future
  actions, the reverse of the classic copycat problem [(Wen 2020)](https://doi.org/10.48550/arXiv.2010.14876).

So a history-conditioned policy can fail in **two directions**. It can over-use the past, reading spurious timing and
path cues. It can also under-use it, ignoring or misreading the facts that actually decide the action. The classic
name for the first is causal confusion, where more information makes imitation worse
[(de Haan 2019)](https://doi.org/10.48550/arXiv.1905.11979) (not read in full).

## 2. Why it matters

- **Memory-dependent tasks are everyday tasks:** searching, counting, putting things back, following multi-step
  recipes, remembering occluded objects. Benchmarks for them (RoboMME
  [(Dai 2026)](https://doi.org/10.48550/arXiv.2603.04639) (not read in full), RMBench
  [(Chen 2026)](https://doi.org/10.48550/arXiv.2603.01229) (not read in full), MIKASA-Robo-VLA
  [(Cherepanov 2026)](https://doi.org/10.48550/arXiv.2610.00604) (not read in full)) appeared only in 2026, which
  shows the field now treats this as a first-class problem.
- **Short context distorts other design choices.** Zeng et al.
  [(2026)](https://doi.org/10.48550/arXiv.2608.15938) argue that long open-loop action chunks mainly help short-context
  policies imitate non-Markovian human demonstrations, at the cost of reactivity. With longer context, the best
  execution horizon moved shorter, toward reactive control. If memory worked reliably, policies could be both
  history-aware and reactive.
- **Today's fixes are expensive.** BPP queries a VLM at 1 Hz with 3 to 5 s latency per query, and its keyframe
  definitions are written by hand for each task. HyMeS [(Y. Zhao 2026)](https://doi.org/10.48550/arXiv.2608.09410)
  uses a coding agent plus VLM checks, and it is limited to tasks whose history fits a compact symbolic state. A
  training-only fix with no deployment cost would remove a real barrier to putting memory on cheap arms such as the
  SO-101.

## 3. What has been tried

| Family | Examples | What it changes | What it leaves open |
|---|---|---|---|
| Longer or better context models | PTP [(Torne 2025)](https://doi.org/10.48550/arXiv.2505.09561), variable-length training [(Agarwal 2026)](https://doi.org/10.48550/arXiv.2606.16447), Gated Memory Policy [(Gao 2026)](https://doi.org/10.48550/arXiv.2604.18933) | Loss, context sampling, gating | Training histories are still only the demos' own histories |
| Memory architectures | HALO, PHASE [(Yang 2026)](https://doi.org/10.48550/arXiv.2612.24579), Divide-and-Remember [(Yu 2026)](https://doi.org/10.48550/arXiv.2610.00982), MemoryVLA [(Shi 2025)](https://doi.org/10.48550/arXiv.2508.19236) (not read in full) | How the past is stored and read | Coverage. D&R averages 38.6% on RoboMME. PHASE does not study train/deploy history shift |
| Semantic compression | BPP (VLM keyframes), Workspace Models [(Dashora 2026)](https://doi.org/10.48550/arXiv.2609.20820) (VLM labels at training time) | Shrinks the input history space | Hand-written, task-specific event prompts. BPP adds deployment latency |
| Symbolic memory | HyMeS (coding agent + VLM verification) | Memory moves out of the network | Only compact symbolic states. Per-episode agent and VLM cost |
| Test-time repair | Event indexing [(C. Zhang 2026)](https://doi.org/10.48550/arXiv.2611.14488) | Rebuilds the memory index at deployment | Blind spot when real repetitions also return the world to an earlier state |
| Temporal augmentation | Pause augmentation (C. Zhang 2026), RESTA [(Jiang 2026)](https://doi.org/10.48550/arXiv.2610.18163), GMP's randomized sampling intervals | Timing within **one** trajectory | Pause augmentation failed. RESTA was not tested on memory tasks |
| Auditing | Counterfactual Memory Audit [(J. Zhang 2026)](https://doi.org/10.48550/arXiv.2609.27247) | Evaluation only ("CMA diagnoses a frozen policy") | No training method |

**The gap.** Everyone agrees on the diagnosis: the policy should depend on the past only through the task state.
HyMeS and Divide-and-Remember both write this definition down explicitly. Still, no method I found generates *new*
training histories **across** demonstrations that preserve the task state and vary everything else. All of the
augmentations above edit one trajectory's timing.

## 4. Why hasn't this been done?

I think there are four reasons, and three of them have recently gone away.

1. **The coverage diagnosis is new.** BPP made the "coverage over histories" argument explicit only in February 2026,
   and then chose to compress histories rather than expand them.
2. **Task-state-labelled memory benchmarks are new.** Splicing needs to know when two histories are equivalent. The
   2026 benchmarks (RoboMME, RMBench, MIKASA-Robo-VLA) finally make that cheap to get in simulation.
3. **Splicing raw video looks wrong.** Pasting frames from two episodes gives visible discontinuities. The recent
   shift to **frozen, cached encoders** (used by PTP, PHASE, Workspace Models and Divide-and-Remember) means the policy
   sees latent tokens, so splicing can be done in latent space at almost no cost.
4. **The field frames memory as an architecture problem.** Most 2026 papers propose a new memory module. A data-side
   fix is less fashionable, but it is exactly what coverage arguments call for.

## 5. The idea

### 5.1 Setup

A demonstration is a sequence of observations and actions. A task is **memory-dependent** if the expert's action
depends on the history *h* only through a compact task state *z = φ(h)*: which drawer, how many done, which tray.
Then the expert policy can be written as π\*(a | o_t, z_t).

This gives an **invariance** and a **sufficiency** requirement for any learned policy π(a | o_t, h_t):

- **Invariance:** if two histories have the same *z*, the action distribution must be the same.
- **Sufficiency:** if two histories differ in *z* at a decision point where the present looks the same, the action must
  differ in the way *z* says.

Naive behavior cloning enforces neither. It only fits the few histories that happen to be in the data, so a
shortcut (the clock, the path, a speed cue) fits just as well. This is exactly what BPP, the clock paper and the audit
observe. The two requirements also match the two failure directions in Section 1: invariance prevents over-use and
sufficiency prevents under-use.

### 5.2 Component A: History Splicing (invariance)

1. **Cache.** Encode every frame once with a frozen encoder (for example DINOv2 or SigLIP) and store the tokens and
   proprioception.
2. **Segment.** Cut each demonstration at **events**, the moments when *z* changes (cue seen, object placed, button
   pressed). Inside a segment, *z* is constant.
3. **Splice.** For a training sample at time *t* in demo *i*, rebuild its history by replacing earlier segments with
   segments from other demos that cover **the same event transition**, such as "grasp key, place in drawer 3".
   Donor segments differ in duration, path, retries and pauses. The present frame and the action label stay those of
   demo *i*.
4. **Match the seams.** Only join segments where proprioception and embedding distance fall below a threshold, for
   example where the robot passes its home pose. A **seam probe** is trained on the side: if a small classifier can
   detect splices easily, the policy could exploit them too, and the threshold is tightened.

This directly targets the clock shortcut. Pause augmentation adds time inside one episode while the count stays fixed,
so time and count still move together in most of the data. Splicing mixes segments of different real lengths for the
same count, which breaks the correlation between elapsed time and progress across the dataset. Whether this
succeeds where pause augmentation failed is hypothesis H2.

### 5.3 Component B: Aliased-pair training (sufficiency)

1. **Mine aliased pairs.** Find pairs of time steps from different demos whose present observations are close in the
   cached embedding space but whose *z* differs. These are the "crossing points" the audit constructs by hand, but
   found automatically in existing data.
2. **Train on both sides of the pair in one batch**, each with its own history and its own action label.
3. **Add a supervised contrastive term** on the policy's memory representation *m*, using *z* as the class: pull
   together memories with the same *z*, whether real or spliced, and push apart memories with different *z*.

The audit showed that memory can be *sensitive* without being *faithful*. This component trains faithfulness
directly at the decision points where it matters.

### 5.4 Component C, optional: a narrow memory channel

Let the past reach the action head only through a small number of memory tokens, while the present and a very short
window pass through normally. A narrow channel makes shortcuts expensive to store, in the same spirit as the
information bottleneck used against copycat agents (Wen 2020). This is an ablation, not the core claim.

### 5.5 Where task-state labels come from

- **Simulation:** free. The simulator knows which drawer and how many.
- **Real robot:** events are needed **at training time only**. Options, from cheapest up: gripper and proprioception
  latches (HyMeS uses these for stage checks); object-change detection; a VLM run offline on recorded data, as
  Workspace Models does. Nothing runs at deployment.
- **Stretch goal:** remove labels entirely by discovering events as the points where the expert's action
  distribution changes for the same-looking present.

### 5.6 Cost

Training: one pass to cache embeddings, then cheap index operations to build spliced histories. Inference: **the
base policy, unchanged**, with no VLM, no retrieval and no agent. It works as a data recipe for any
history-conditioned policy, in the same way image augmentation works for any vision model.

## 6. Alternatives I considered

| Idea | Why I didn't choose it as the main line |
|---|---|
| A new memory architecture | Crowded: at least ten 2026 papers. An architecture doesn't add coverage. Splicing can be applied **on top** of any of them |
| Adaptive action-chunk length | Also crowded (entropy-based, flow-uncertainty and continuation-head methods in 2026). It treats a symptom of short context |
| DAgger-style on-policy data | Needs an expert online, so it is expensive for real manipulation. Note that on-policy deep RL trains on the agent's own histories, which may be why RL policies use memory more reliably. Splicing is an offline substitute for that coverage |
| VLM at deployment | 3 to 5 s latency per query (BPP) and per-task prompts |
| Generative world model to "imagine" histories | Possible later. Much more expensive, and the generated histories could carry their own artifacts |
| **Turn the memory audit into the training objective** | **Chosen.** Cheap, model-agnostic, directly targets both failure directions, and easy to test and to falsify |

## 7. Experiments

All stages need modest compute: small diffusion policies on cached embeddings, single GPU.

### Stage 0: toy diagnostic (weeks 1 to 3, go/no-go)

Two minimal simulated tasks with a scripted expert whose timing varies naturally through pauses and retries:
**cue-then-act** (a cue is shown once, and later the robot must open the matching drawer) and **count-N** (press a
button after N picks). The policy is a UNet diffusion policy with cross-attention over history, which Agarwal et al.
recommend for long-context, low-data training, and it uses a frozen encoder.

Compare: current-only; naive history; history + splicing; history + splicing + aliased pairs.

**Go/no-go:** if splicing does not reduce the history-shift gap (defined below) by at least 30% relative to naive
history, stop and re-examine the coverage hypothesis before scaling up.

### Stage 1: public benchmarks (weeks 4 to 10)

- RoboMME counting and permanence suites, where the clock shortcut was measured.
- RMBench and/or MIKASA-Robo-VLA, depending on compute.
- Apply the recipe to at least **three base policies** (naive-history DP, PTP, and a PHASE- or GMP-style memory) to
  test whether it is architecture-agnostic.
- Negative control: robomimic Square and Tool Hang, Markovian tasks where long history is known to hurt (Gated Memory
  Policy reports this as its first finding). The recipe must not make these worse.

### Stage 2: real robot (weeks 10 to 16)

Lab arms (PiPER, SO-101 with LeRobot). Two tasks with 50 to 100 teleoperated demos each:

- **Put Back**, the same decision the audit measured on PiPER (6 of 32 correct).
- **Count-and-press**, a counting task.

Events come from gripper and proprioception latches plus offline checks.

### Metrics

- **Success rate** with 95% Wilson intervals: at least 100 episodes per condition and 3 seeds in simulation, 20 to 30
  trials per condition on hardware.
- **History-shift gap:** accuracy of a linear probe predicting *z* from the policy's memory on training histories minus
  its accuracy on the policy's own rollout histories. This is BPP's failure, measured directly.
- **Audit scores:** sensitivity and faithfulness on crossing pairs, following the Counterfactual Memory Audit protocol.
- **Null-event robustness:** pauses, fidgets and air-grasps, following C. Zhang et al.
- **Cost:** training time and inference latency. Inference latency should equal the base policy's.

### Hypotheses and how each could fail

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1 | Splicing shrinks the history-shift gap and raises success over naive history | Gap or success is not significantly better across 3 seeds |
| H2 | Splicing removes the clock shortcut where pause augmentation did not | The null-event drop is not smaller than with pause augmentation, or success without null events falls |
| H3 | Aliased-pair training raises audit faithfulness beyond splicing alone | No significant gain in faithfulness |
| H4 | Gains hold across base architectures | Gains appear in only one architecture |
| H5 | No regression on Markovian tasks | Square or Tool Hang success drops significantly |

A negative result on H1 would also be worth reporting: it would suggest that coverage is not the main bottleneck,
contrary to the current explanation.

## 8. Risks

| Risk | Mitigation |
|---|---|
| The policy learns to detect splice seams | Seam matching, the seam probe, a "natural histories only" held-out evaluation |
| Real task-state labels are noisy | Start with proprioceptive latches; measure the effect of label noise in simulation by corrupting *z* |
| Too few aliased pairs in small datasets | Collect demos whose paths deliberately cross; mine pairs with relaxed thresholds |
| Gains vanish at large data scale | Report a scaling curve. A data-efficiency win is still useful for small labs and cheap arms |
| Someone publishes it first | Stage 0 is fast. Publish the toy diagnostic early as a workshop paper |

## 9. Timeline

| Weeks | Milestone |
|---|---|
| 1 to 3 | Toy tasks, splicing toolkit on cached embeddings, go/no-go on H1 |
| 4 to 7 | RoboMME integration, H1 and H2 on counting tasks |
| 8 to 10 | Aliased pairs (H3), second and third base policies (H4), Markovian control (H5) |
| 10 to 14 | Real-robot demos and events, hardware evaluation |
| 14 to 16 | Write-up: workshop paper first, then a full conference submission (CoRL or ICRA) |

## 10. Resources

- One GPU with at least 24 GB for diffusion policies on cached embeddings. Larger VLA backbones are optional.
- Lab arms for Stage 2 (PiPER and SO-101), with LeRobot for data collection.
- Guidance on benchmark setup and real-robot evaluation protocol.

## 11. Extension to legged robots

For on-policy RL, the agent already trains on its own histories, so I expect smaller gains there. The recipe is more
relevant where legged policies are learned **offline**, for example from teleoperation or motion-capture logs, or
distilled without online DAgger. Memory-dependent locomotion examples include remembering terrain seen before it is
occluded and counting stair steps. It also connects to my
[latency study in this repository](../../../README.md): when sensor timing shifts at deployment, the history a policy
sees shifts too, and splicing with varied real timings may make history-conditioned locomotion less sensitive to it.
This is speculative and not part of the core plan.

## 12. Novelty check and its limits

On 2027-01-03 I searched for history augmentation, counterfactual histories, splicing or
recombining demonstrations for memory policies, trajectory stitching, and equivalent-history augmentation in POMDPs.
I then read the closest papers in full: BPP, PTP, HALO, PHASE, Workspace Models, HyMeS, Divide-and-Remember, the
clock paper, the Counterfactual Memory Audit, Gated Memory Policy, RESTA and the variable-length training paper.
None of them trains on cross-demonstration, task-state-preserving spliced histories.

The nearest neighbours:

- **Counterfactual Memory Audit:** builds counterfactual history pairs, but only to evaluate frozen policies.
- **Pause augmentation and RESTA:** edit timing within a single trajectory.
- **Trajectory stitching in offline RL** (for example the Decision Transformer line of work): joins segments to
  improve **return**, not to teach **memory invariance**.
- **FLARE** [(G. Zhao 2026)](https://doi.org/10.48550/arXiv.2608.26645) (not read in full): recombines segments with
  perturbation bridges for **failure recovery**, not memory.

**Confidence:** Medium that the exact idea is unpublished as of January 2027. This field moves weekly, and I did not
run a systematic arXiv query for the last few weeks. I will re-check before Stage 1.

---

## References

All arXiv DOIs were resolved on 2027-01-03. "(not read in full)" marks papers I know only from the abstract or a
snippet; no claim in this proposal depends on them. The other papers were read through summaries of their full text,
so exact numbers quoted here should be checked against the papers before reuse.

- Agarwal et al. 2026. Training and Evaluating Diffusion Policies with Long Context Lengths. https://doi.org/10.48550/arXiv.2606.16447
- Chen et al. 2026. RMBench. https://doi.org/10.48550/arXiv.2603.01229 (not read in full)
- Cherepanov et al. 2026. MIKASA-Robo-VLA. https://doi.org/10.48550/arXiv.2610.00604 (not read in full)
- Dai et al. 2026. RoboMME. https://doi.org/10.48550/arXiv.2603.04639 (not read in full)
- Dashora et al. 2026. Workspace Models. https://doi.org/10.48550/arXiv.2609.20820
- de Haan, Jayaraman, Levine 2019. Causal Confusion in Imitation Learning. https://doi.org/10.48550/arXiv.1905.11979 (not read in full)
- Gao et al. 2026. Gated Memory Policy. https://doi.org/10.48550/arXiv.2604.18933
- Jiang et al. 2026. RESTA. https://doi.org/10.48550/arXiv.2610.18163
- Shah et al. 2026. HALO: Memory Retrieval in Visuomotor Policies for Long-Horizon Robot Control. https://doi.org/10.48550/arXiv.2606.25136
- Shi et al. 2025. MemoryVLA. https://doi.org/10.48550/arXiv.2508.19236 (not read in full)
- Sobol Mark et al. 2026. BPP: Long-Context Robot Imitation Learning by Focusing on Key History Frames. https://doi.org/10.48550/arXiv.2602.15010
- Torne et al. 2025. Learning Long-Context Diffusion Policies via Past-Token Prediction. https://doi.org/10.48550/arXiv.2505.09561
- Wen et al. 2020. Fighting Copycat Agents in Behavioral Cloning from Observation Histories. https://doi.org/10.48550/arXiv.2010.14876
- Yang et al. 2026. PHASE. https://doi.org/10.48550/arXiv.2612.24579
- Yu et al. 2026. Divide-and-Remember. https://doi.org/10.48550/arXiv.2610.00982
- Zeng et al. 2026. Revisiting Open-Loop Execution in Robotics. https://doi.org/10.48550/arXiv.2608.15938
- C. Zhang et al. 2026. Is Your Robot's Memory Just a Clock? https://doi.org/10.48550/arXiv.2611.14488
- J. Zhang et al. 2026. Memory That Changes Action Is Not Memory That Guides It. https://doi.org/10.48550/arXiv.2609.27247
- G. Zhao et al. 2026. FLARE. https://doi.org/10.48550/arXiv.2608.26645 (not read in full)
- Y. Zhao et al. 2026. Skills in Weights, Memory in Code (HyMeS). https://doi.org/10.48550/arXiv.2608.09410
