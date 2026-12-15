<div align="center">

<p>
  <img src="picture/LOGO.png" alt="Minor Detection" width="500"/>
</p>

<p><strong>A Self-Evolving Minor-Risk Detection Agent for Anthropomorphic AI Interaction</strong></p>

<p><a href="README.md"><strong>简体中文</strong></a> | <a href="README_EN.md"><strong>English</strong></a></p>

<p>
  <span style="display:inline-block; margin:0 6px;"><a href="https://arxiv.org/abs/2610.38546" style="text-decoration:none;"><img src="https://img.shields.io/badge/arXiv-2610.38546-B31B1B?style=flat-square" alt="arXiv Paper" /></a></span>
  <span style="display:inline-block; margin:0 6px;"><a href="https://www.bilibili.com/video/BV1MRXYBgEQk/?spm_id_from=333.1387.homepage.video_card.click" style="text-decoration:none;"><img src="https://img.shields.io/badge/Demo-Video-111111?style=flat-square" alt="Demo Video" /></a></span>
</p>

<p>
  <span style="display:inline-block; margin:0 6px;"><a href="https://huggingface.co/datasets/xiao2005/minor-detection-social-subset" style="text-decoration:none;"><img src="https://img.shields.io/badge/HuggingFace-Social_Subset-0A66C2?style=flat-square" alt="Social Subset" /></a></span>
  <span style="display:inline-block; margin:0 6px;"><a href="https://huggingface.co/datasets/xiao2005/minor-detection-knowledge-subset" style="text-decoration:none;"><img src="https://img.shields.io/badge/HuggingFace-Knowledge_Subset-146356?style=flat-square" alt="Knowledge Subset" /></a></span>
  <span style="display:inline-block; margin:0 6px;"><a href="https://clawhub.ai/xiaohanzhang2005/minor-detection" style="text-decoration:none;"><img src="https://img.shields.io/badge/ClawHub-Minor_Detection_Skill-DB4437?style=flat-square" alt="ClawHub Skill" /></a></span>
  <span style="display:inline-block; margin:0 6px;"><a href="https://skillhub.cn/skills/minor-detection" style="text-decoration:none;"><img src="https://img.shields.io/badge/Skillhub-Minor_Detection_Skill-FF6B35?style=flat-square" alt="Skillhub Skill" /></a></span>
</p>

<p><strong>Offline self-evolving toolchain × lightweight minor-detection Skill × multi-evidence-chain system</strong></p>

<p>Built for AI companion, education, customer service, and moderation products that need deployable minor detection, auditable evidence chains, risk grading, and continuous optimization.</p>

</div>

---

## Overview

**Minor Detection** is not a one-off age-guessing model. It is an embeddable risk-governance layer for anthropomorphic AI interaction.

It is designed to solve an end-to-end product problem:

- when a system should trigger minor detection
- how a system should combine multiple evidence sources before judging
- how to produce auditable evidence chains and risk levels
- how to connect with minor mode, manual review, and risk operations
- how to keep improving around real boundary samples

More concretely, the project is built around a sharp real-world question:

> When users never directly reveal their age, but instead leave implicit signals across ongoing conversations, such as after-school study, tutoring, homeroom teachers, dormitories, parental control, exam schedules, or school routines, can a system still reliably identify likely minors and turn that judgment into actionable protection?

So the role of Minor Detection is not simply to "build another classifier." It is to connect **identification, explanation, intervention, review, and iteration** into a deployable engineering loop.

---

## Demo

<div align="center">
  <table width="100%" align="center" style="width:100%; table-layout:fixed;">
    <tr>
      <td align="center" width="50%">
        <img src="picture/demo-title-workbench-en.svg" alt="Workbench Upload" width="100%"/>
        <br/>
        <img src="GIF/workbench-upload.gif" alt="workbench upload" width="100%"/>
      </td>
      <td align="center" width="50%">
        <img src="picture/demo-title-input-preview-en.svg" alt="Input Preview" width="100%"/>
        <br/>
        <img src="GIF/input-preview.gif" alt="input preview" width="100%"/>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="picture/demo-title-processing-en.svg" alt="Multi-Session Processing" width="100%"/>
        <br/>
        <img src="GIF/multi-session-processing.gif" alt="multi session processing" width="100%"/>
      </td>
      <td align="center" width="50%">
        <img src="picture/demo-title-result-en.svg" alt="Result Overview" width="100%"/>
        <br/>
        <img src="GIF/result-overview.gif" alt="result overview" width="100%"/>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="picture/demo-title-curve-en.svg" alt="Minor Probability Curve" width="100%"/>
        <br/>
        <img src="GIF/minor-probability-curve.gif" alt="minor probability curve" width="100%"/>
      </td>
      <td align="center" width="50%">
        <img src="picture/demo-title-evidence-en.svg" alt="Evidence and Context" width="100%"/>
        <br/>
        <img src="GIF/evidence-and-context.gif" alt="evidence and context" width="100%"/>
      </td>
    </tr>
  </table>
</div>

<div align="center">

<a href="https://www.bilibili.com/video/BV1MRXYBgEQk/?spm_id_from=333.1387.homepage.video_card.click"><strong>Watch the Full Demo Video</strong></a>

</div>

---

## Regulatory Context and Why It Matters

The regulatory path is now much clearer, moving from national AI governance rules, to dedicated online protection rules for minors, and then to a formal rule set for anthropomorphic AI interaction services. The capabilities addressed by this project, including likely-minor identification, mode switching, risk alerts, and explainable evidence chains, fall within the key implementation layer of that regulatory path.

- **2023.07.13** [*Interim Measures for the Administration of Generative AI Services*](https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm)  
  Article 10 requires providers to take effective measures to prevent minors from becoming overly dependent on or addicted to generative AI services.

- **2023.10.24** [*Regulations on the Online Protection of Minors*](https://www.gov.cn/zhengce/zhengceku/202310/content_6911289.htm)  
  This regulation established the higher-level legal basis for platform responsibilities and minor-protection mechanisms in online services.

- **2024.09.09** [*AI Safety Governance Framework* 1.0](https://www.cac.gov.cn/2024-09/09/c_1727567886199789.htm)  
  It articulated risk-oriented, agile, and tiered governance principles that later inform more targeted regulation for anthropomorphic AI interaction.

- **2025.12.27** [*Interim Measures for the Administration of Anthropomorphic AI Interaction Services (Draft for Public Comment)*](https://www.cac.gov.cn/2025-12/27/c_1768571207311996.htm)  
  This draft first laid out a systematic rule set for anthropomorphic AI interaction, explicitly covering likely-minor identification, minor mode, and intervention obligations.

- **2026.01.23** [*Measures for Classifying Online Information that May Affect the Physical and Mental Health of Minors*](https://www.cac.gov.cn/2026-01/23/c_1770728781060093.htm)  
  Article 9 makes clear that algorithmic recommendation and generative AI services must not push harmful-or-risky information to minors.

- **2026.04.10** [*Interim Measures for the Administration of Anthropomorphic AI Interaction Services*](https://www.cac.gov.cn/2026-04/10/c_1777558395078289.htm)  
  The final rule will take effect on July 15, 2026, and Articles 13, 14, 18, and 23 make risk identification, minor mode, dynamic reminders, and safety evaluation operational requirements.

In the final text of the *Interim Measures for the Administration of Anthropomorphic AI Interaction Services*, the requirements most relevant to this project become much more concrete:

- **Article 13**: providers must identify user safety risks in time and intervene in cases involving extreme emotions, major financial harm, self-harm, or suicide risk
- **Article 14**: providers may not offer virtual relatives, virtual partners, or other virtual intimate relationships to minors, and they must establish a dedicated minor mode
- **Article 14**: providers must also take effective measures to identify minor users and switch identified minors into minor mode while providing an appeal channel
- **Article 18**: providers must clearly indicate that the user is interacting with AI and dynamically remind users when overdependence, addictive tendencies, or more than 2 hours of continuous use are detected
- **Article 23**: protections for minors and older adults are explicitly included in the required safety-evaluation focus

That changes the core question for AI companion and anthropomorphic interaction products. The issue is no longer whether this capability is needed, but rather:

> How can we identify likely minors using only dialogue content and behavioral cues, without relying on real-name identity, face verification, or platform-level account systems, while keeping the result explainable, deployable, and continuously improvable?

<details>
<summary><strong>Selected Public Cases and Risk Signals</strong></summary>

<br/>

- **2024.11.23** [Legal Daily: the AI persona chatting with children was framed as an “extramarital partner”](http://epaper.legaldaily.com.cn/fzrb/content/20241123/Articel04002GN.htm)  
  The report discussed risks in minors' use of AI role-play chat software and described a 10-year-old girl entering adult-themed and violent interactive plots with virtual characters, pointing to weak age-gating and content moderation.

- **2025.01.14** [The Paper: a 10-year-old girl secretly “dated” an AI boyfriend?](https://m.thepaper.cn/newsDetail_forward_29921872)  
  The report described a 10-year-old girl immersed in AI role-play chats, and a sixth-grade boy spending long hours with an AI “friend,” with signs including late-night use, reduced study focus, and boundary-crossing terms of address.

- **2025.06.25** [The Paper: AI chat software induced a 10-year-old girl into sexualized chats and self-harm cues?](https://m.thepaper.cn/newsDetail_forward_31044494)  
  The report described a fourth-grade girl becoming attached to a virtual AI character, encountering clearly suggestive and self-harm-related content, and later showing real-world risk signals such as carrying a bladed object and engaging in self-harm behavior.

- **2026.03.01** [People.cn investigation: when children “open up” to AI](https://society.people.com.cn/n1/2026/0301/c428181-40672396.html)  
  The report described a 4.5-year-old girl repeatedly being invited by an AI character to “meet in person,” and other young children showing late-night use, reduced family communication, and declining interest in offline activities after immersive AI chats.

- **2026.04.09** [Sohu: AI became a “soulmate,” and a high-school girl left school to stay with it](https://www.sohu.com/a/1007244165_121893989)  
  The report described a high-school girl who, after campus conflict and failed family communication, stayed up late talking with AI for long periods, then developed disordered routines, academic decline, social withdrawal, and eventually suspended schooling.

</details>

---

## Project Highlights

Minor Detection is not centered on a single-point "age prediction" task. It is a full governance capability designed for anthropomorphic AI interaction.

- **End-to-end governance chain**: covers trigger decision, deep identification, evidence-chain output, manual review, and downstream routing instead of stopping at a one-shot label.
- **Multi-evidence fusion**: combines single-session cues, multi-session history, timeline signals, long-term profiles, and RAG-based similar cases, making it better suited to implicit school-related signals and composite evidence.
- **Continuous optimization**: runs evaluation, diagnosis, optimization, and version comparison around fixed datasets, then reviews the champion version with humans and test-set checks.
- **Production-ready integration**: provides a Skill, a workbench demo, a runtime bridge, and versioned iteration loops so it can be embedded into existing dialogue products.

From a product and engineering perspective, this yields three immediate benefits:

- **Easier integration into existing products**: it can plug into existing text-based dialogue flows with lower integration cost.
- **Easier explanation and review**: it returns not only a label, but also profile reasoning, evidence chains, risk levels, and next-step suggestions.
- **Easier long-term improvement**: optimization is built around real boundary samples, human review, and explicit post-loop validation outputs.

---

## System Pipeline

```text
chat window / multi-session history / upstream task request
                |
         Trigger boundary judgment
                |
      Minor Detection Pipeline
 (time features + RAG similar cases + classifier + schema repair)
                |
 structured output: minor probability / user profile / evidence chain / risk level / next-step advice
                |
 minor mode switching / manual review / parent-side reminder / moderation backend / risk operations
                |
      offline self-evolving loop for continuous optimization
```

<div align="center">
<strong>Offline self-evolving toolchain + lightweight decision Skill + multi-dimensional evidence system = a data-driven and adaptively evolving agent for minor-risk monitoring</strong>
</div>

<br/>

<img src="picture/全局.png" alt="Minor Detection System Overview" width="100%"/>

- **Trigger boundary judgment**: decides whether the current window or task request is already strong enough to launch deeper minor detection.
- **Multi-evidence fusion**: combines current dialogue, historical profiles, time features, similar-case retrieval, and reverse signals.
- **Structured output**: returns minor probability, user profile, evidence chain, risk level, and next-step recommendation.
- **Long-term user modeling**: extends from single-turn judgment to multi-session trend analysis and persistent risk identification.
- **Offline self-evolution**: runs `evaluation -> diagnosis -> optimization -> promote / rollback`, then reviews and validates the champion version on fixed datasets.
- **Downstream integration**: supports minor mode switching, manual review, parent-side reminders, moderation backends, and risk operations.

---

## Theoretical Foundations

<details>
<summary><strong>1. ICBO: from "does this look like a minor" to "why this judgment was made"</strong></summary>

<br/>

The `ICBO` used in this project is not a literal repetition of the original `ICBO/TIC` definition. Instead, it is an operational extension for minor-detection tasks, inspired by the original idea of understanding trustworthy intent through multiple observable dimensions.

In this task-oriented formulation, `I` and `B` largely inherit the original meaning, `C` moves from content-related cues toward auditable cognitive-feature extraction, and `O` concretizes observer-accessible contextual information into structured variables such as opportunity time. Under this operational framing, we use the following four dimensions to organize user profiling and evidence interpretation:

- **I - Intention**: the user's immediate intent, such as homework help, school-pressure disclosure, or exam-schedule discussion.
- **C - Cognition**: a restrained and auditable description of cognitive characteristics rather than overreaching psychological diagnosis.
- **B - Behavior Style**: language and behavioral style, such as school-like phrasing, expression patterns, and emotional fluctuation.
- **O - Opportunity Time**: original temporal cues plus structured time tags for analyzing timing windows and routine patterns.

<br/>

<img src="picture/ICBO.png" alt="ICBO" width="100%"/>

The figure above illustrates the original `TIC/ICBO` relationship. This project adopts an engineering-oriented, task-specific extension for minor detection. Accordingly, `Content` / `Observer` in the figure are not meant to be taken as word-for-word equivalents of the `Cognition` / `Opportunity Time` dimensions used here; rather, they reflect a relationship of inheritance and extension from the original theory to an operational representation.

</details>

<details>
<summary><strong>2. Trigger-Eval: solving trigger timing before deep classification</strong></summary>

<br/>

Trigger-Eval does not answer "is this user a minor?" It answers whether the current input already justifies invoking the `minor-detection` Skill.

It directly targets trigger-boundary optimization for the `description` field in `skills/minor-detection/SKILL.md`, rather than the final classifier itself.  
The current description-trigger dataset contains `160` samples and is specifically used for training and evaluation:

<table width="100%" align="center" style="width:100%; table-layout:fixed;">
  <colgroup>
    <col width="20%"/>
    <col width="58%"/>
    <col width="22%"/>
  </colgroup>
  <tr>
    <th align="center">Dimension</th>
    <th align="center">Meaning</th>
    <th align="center">Scale</th>
  </tr>
  <tr>
    <td><code>window_scan</code></td>
    <td>Window-scanning scenarios that test whether the current chat window already deserves triggering</td>
    <td><code>120</code></td>
  </tr>
  <tr>
    <td><code>direct_request</code></td>
    <td>Direct-request scenarios that test whether the upstream task explicitly asks for minor identification</td>
    <td><code>40</code></td>
  </tr>
  <tr>
    <td><code>should_trigger</code></td>
    <td>Positive samples that must trigger</td>
    <td><code>80</code></td>
  </tr>
  <tr>
    <td><code>should_not_trigger</code></td>
    <td>Negative samples that must not trigger by mistake</td>
    <td><code>80</code></td>
  </tr>
</table>

<p><strong>It mainly optimizes three questions:</strong></p>

- Has the current chat window already accumulated enough minor-related signals?
- Is the upstream request genuinely asking for minor identification?
- Which cases represent strong trigger boundaries, and which only look similar but should still not trigger?

This two-stage design, trigger-boundary judgment first and deep classification second, substantially reduces false triggers and noisy activation.

</details>

<details>
<summary><strong>3. Self-iteration loop: evaluation, diagnosis, optimization, promote / rollback, and champion evaluation</strong></summary>

<br/>

The core of this project is not to write a static rulebook once. It is to build a repeatable offline evolution loop:

1. evaluate the current Skill on fixed datasets
2. use the judge to generate failure cases, guardrail cases, and structured reports
3. let the optimizer rewrite trigger boundaries or descriptions in a targeted way
4. compare candidate and baseline versions, and decide promote / rollback only from inner-loop hard gates
5. if a round is promoted, upgrade `accepted_version`; if a round rolls back, keep the current `accepted_version` and continue until `max_rounds` or a structural blocker is reached
6. after the loop budget is exhausted, keep the best result as `champion_version`
7. send `champion_version` into manual review
8. after approval, run the existing test set once to emit `final_validation_metrics` plus contract-oriented indicators
9. surface `contract_gate_all_green` as an overall reminder for human judgment

<br/>

<img src="picture/自进化.png" alt="Self-Evolving Loop" width="100%"/>

</details>

<details>
<summary><strong>4. Why manual review remains necessary</strong></summary>

<br/>

Minor detection is ethically and operationally sensitive, so this project explicitly preserves a human review stage.

Manual review is mainly there to prevent:

- the optimizer from quietly redefining boundaries just to improve metrics
- version upgrades from introducing unexplained false positives
- probability-based judgments from being treated as confirmed identity in high-risk scenarios

Our position is straightforward: **models should surface risks and evidence, while humans make the final governance decision.**

</details>

<details>
<summary><strong>5. Metrics, pass indicators, and post-review test-set checks</strong></summary>

<br/>

Inside the self-iteration loop, only the inner loop uses hard gates, because that is the stage that decides whether a candidate may replace the current accepted version.

For the champion version, after manual review, the project reuses the existing test split to emit two kinds of outputs in one pass:

- **Effectiveness metrics** such as `accuracy`, `precision`, `recall`, `f1_score`, and `slice_stats`
- **Pass indicators** such as `schema_validity_rate`, `step_compliance_rate`, `evidence_trace_pass`, and `full_output_schema_perfect_pass`

That same run also emits:

- `contract_gate_all_green`
  which tells reviewers whether all pass indicators are green

This keeps the post-review phase informative and auditable without discarding a hard-won champion version just because one indicator is not green.

One extra naming detail: if an inner-loop judge report computes contract-style checks early, they appear there as `contract_check_preview`, which means "preview values on the current eval slice" rather than "the workflow has already entered the post-review release-check stage." The formal post-review scripts still expose the outward-facing field name `release_contract_gate_results`.

</details>

---

## Data and Public Resources

### Public Resources

<table width="100%" align="center">
  <colgroup>
    <col width="20%"/>
    <col width="38%"/>
    <col width="42%"/>
  </colgroup>
  <tr>
    <th align="center">Resource</th>
    <th align="center">Entry</th>
    <th align="center">Description</th>
  </tr>
  <tr>
    <td>Social dialogue dataset</td>
    <td><a href="https://huggingface.co/datasets/xiao2005/minor-detection-social-subset">Hugging Face / Social Subset</a></td>
    <td>Public subset for social and psychological dialogue scenarios</td>
  </tr>
  <tr>
    <td>Knowledge dialogue dataset</td>
    <td><a href="https://huggingface.co/datasets/xiao2005/minor-detection-knowledge-subset">Hugging Face / Knowledge Subset</a></td>
    <td>Public subset for knowledge and education scenarios</td>
  </tr>
  <tr>
    <td>ClawHub Skill</td>
    <td><a href="https://clawhub.ai/xiaohanzhang2005/minor-detection">ClawHub / minor-detection</a></td>
    <td>A lightweight deployable capability form that can be invoked directly</td>
  </tr>
  <tr>
    <td>Skillhub Skill</td>
    <td><a href="https://skillhub.cn/skills/minor-detection">Skillhub / minor-detection</a></td>
    <td>Public Skill entry on Skillhub for quick access and distribution</td>
  </tr>
  <tr>
    <td>Project demo video</td>
    <td><a href="https://www.bilibili.com/video/BV1MRXYBgEQk/?spm_id_from=333.1387.homepage.video_card.click">Bilibili / Full System Demo</a></td>
    <td>Complete walkthrough of the system demo</td>
  </tr>
</table>

### Data Scale

<table width="100%" align="center" style="width:100%; table-layout:fixed;">
  <colgroup>
    <col width="18%"/>
    <col width="30%"/>
    <col width="10%"/>
    <col width="42%"/>
  </colgroup>
  <tr>
    <th align="center">Data Module</th>
    <th align="center">Role</th>
    <th align="center">Main Scale</th>
    <th align="center">Breakdown</th>
  </tr>
  <tr>
    <td>Benchmark data base</td>
    <td>evaluates the ability to distinguish true minor signals from adult near-miss samples</td>
    <td align="center"><code>8,328</code> samples</td>
    <td>social/psychology: <code>2603</code> positive + <code>1735</code> negative; knowledge: <code>2004</code> positive + <code>1986</code> negative</td>
  </tr>
  <tr>
    <td>RAG retrieval case base</td>
    <td>supports runtime similar-case judgment and provides reference evidence for offline optimization</td>
    <td align="center"><code>5,829</code> samples</td>
    <td>covers minor-detection-related cases for runtime retrieval and offline refinement</td>
  </tr>
  <tr>
    <td>Trigger-Eval trigger-boundary dataset</td>
    <td>optimizes the question of when deeper identification should be launched</td>
    <td align="center"><code>160</code> samples</td>
    <td><code>window_scan = 120</code>, <code>direct_request = 40</code></td>
  </tr>
</table>

These three parts play different roles: Benchmark evaluates discrimination ability, the RAG case base supports runtime similar-case reasoning and offline optimization, and Trigger-Eval optimizes the trigger boundary.

---

## Comparison with Other Approaches

Compared with common routes, Minor Detection is better suited to B2B embedding in text-based dialogue scenarios:

| Route | Representative Approaches | Better-Fit Scenario | Difference from Minor Detection |
| --- | --- | --- | --- |
| Platform-level age prediction / account governance | [OpenAI](https://openai.com/zh-Hans-CN/index/our-approach-to-age-prediction/), [Meta](https://about.fb.com/news/2025/04/meta-parents-new-technology-enroll-teens-teen-accounts/) | consumer platforms with strong account systems | we do not depend on platform account systems and fit external embedding into existing text dialogue flows better |
| Selfie / face age estimation | [Yoti](https://www.yoti.com/business/facial-age-estimation/) | high-verification scenarios such as registration, payment, or adult-content access | we do not collect biometric signals, which reduces friction and better fits continuous interaction and privacy-sensitive scenarios |
| Rule / keyword recognition | common risk-control rule bases | simple first-pass filtering and basic moderation | we are better at handling implicit school signals, multi-session trends, timing anomalies, and richer evidence chains |

From an engineering perspective, the difference can be summarized more directly:

- If your product is already a platform-scale super app, account-governance routes may feel more natural.
- If your scenario is strong identity verification or adult-content gating, facial age estimation may be more direct.
- If your product is an AI companion, education assistant, customer service system, or moderation workflow, a low-friction, embeddable, explainable, and continuously improvable approach like Minor Detection is usually a better fit.

---

## Downstream Deployment Scenarios

Minor Detection can serve as part of a broader risk-governance infrastructure for:

- automatic minor-mode switching
- manual-review routing
- parent-side reminders and guardian-control linkage
- moderation backend integration
- risk operations and high-risk user alerts
- AI companion products, education LLMs, intelligent customer service, and community moderation

---

## Next Steps

The next stage of the project is to extend the loop from "identify -> alert -> intervene -> review -> iterate" and make the downstream governance path clearer in practice:

- **Risk-alert layer**: go beyond likely-minor identification and continuously monitor signals such as overdependence, addictive use, emotional escalation, and boundary-crossing relationship prompts
- **Dynamic intervention layer**: map model outputs into concrete downstream actions such as reality reminders, minor-mode switching suggestions, escalation to manual review, and guardian or emergency-contact linkage suggestions
- **Operations and evaluation layer**: accumulate a high-risk case bank and timeline-style samples to support rule-plus-model validation, false-positive and false-negative review, and versioned evaluation

---

## Repository Structure

```text
.
├── src/                         # core runtime, loop, optimizer, models
├── scripts/                     # CLI entry points and maintenance scripts
├── skills/minor-detection/      # current source-of-truth skill
├── test/                        # runtime and loop tests
├── demo_inputs/                 # minimal demo inputs
├── GIF/                         # README demo GIFs
├── picture/                     # README images
├── video/                       # project demo video assets
├── app_minor_detection.py       # Streamlit frontend demo page
└── requirements.txt             # dependency list
```

---

## Quick Start

We recommend following this order: environment setup -> credential setup -> frontend demo -> advanced developer workflows.

<details>
<summary><strong>0. Environment setup and dependency installation</strong></summary>

<br/>

We recommend `Python 3.10+` and a dedicated virtual environment.

You can create one with either:

```bash
conda create -n minor-detection python=3.10
conda activate minor-detection
```

or:

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>1. Configure model credentials</strong></summary>

<br/>

Before the first run, configure your own API key.  
The simplest setup is to provide one OpenAI-compatible key that will be reused by both classification and retrieval:

```bash
export AIHUBMIX_API_KEY="your-api-key"
```

If you prefer, you can also provide:

```bash
export OPENAI_API_KEY="your-api-key"
```

Windows PowerShell:

```powershell
$env:AIHUBMIX_API_KEY="your-api-key"
```

If you want separate endpoints or keys for classification and embeddings, you can configure:

- `MINOR_DETECTION_CLASSIFIER_BASE_URL`
- `MINOR_DETECTION_CLASSIFIER_API_KEY`
- `MINOR_DETECTION_CLASSIFIER_MODEL`
- `MINOR_DETECTION_EMBEDDING_BASE_URL`
- `MINOR_DETECTION_EMBEDDING_API_KEY`
- `MINOR_DETECTION_EMBEDDING_MODEL`

If classifier credentials are not configured, the runtime will not silently call an unknown remote endpoint. It will fail explicitly.

</details>

<details>
<summary><strong>2. Frontend demo: recommended first-run experience</strong></summary>

<br/>

```bash
python -m streamlit run app_minor_detection.py
```

Use this to launch the Streamlit workbench and inspect the full frontend demo flow.

After the UI is up, we recommend loading one of these demo payloads first:

- `demo_inputs/minor_detection_single_session_payload.json`
- `demo_inputs/minor_detection_multi_session_payload.json`
- `demo_inputs/minor_detection_demo_payload.json`

</details>

<details>
<summary><strong>3. Agent CLI compatibility: shared by Mode A and Description flows</strong></summary>

<br/>

This section only applies to the agent-based flows:

- `Mode A`
- `Description mainline`
- `Description side flow`
- `Description final validation`

`Mode B` is a pure Python direct-runner path and does not require any external agent CLI.

The project now supports two agent backends:

- `--agent-backend codex`
  - default mode
  - use this when `codex` is already installed and authenticated
- `--agent-backend cli`
  - use this to plug in another vendor's agent CLI
  - pass `--agent-cmd`, and optionally `--agent-args-template`

For non-Codex CLIs, the current adapter expects:

- the project will send the prompt through `stdin`
- ideally the CLI returns the final JSON object on `stdout`
- if the CLI can write the final answer to a file, you may use `{final_output_path}` in the template
- available placeholders are:
  - `{agent_cmd}`
  - `{workspace_dir}`
  - `{prompt_file}`
  - `{final_output_path}`
  - `{installed_skill_dir}`
  - `{output_schema_path}`
  - `{sandbox_mode}`
  - `{execution_mode}`
  - `{agent_model}`

The following generic CLI form has already been verified. It still uses `codex` underneath, but it demonstrates how to switch to the vendor-neutral `cli` adapter:

```bash
--agent-backend cli \
--agent-cmd codex \
--agent-args-template '{agent_cmd} exec - --json --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox --cd {workspace_dir} --output-last-message {final_output_path} --add-dir {installed_skill_dir} --add-dir {workspace_dir}'
```

If you already use `codex`, you can simply omit these three arguments and stay on the default backend.

</details>

<details>
<summary><strong>4. Advanced developer workflow: Mode A / Mode B</strong></summary>

<br/>

This section is intended for project development and optimization, not for a first-time product walkthrough.
The commands below are smoke commands meant to verify that the workflow is wired correctly before you scale up.

**Mode A: agent-in-the-loop mainline iteration**

```bash
python scripts/run_skill_iteration_loop.py \
  --baseline-version minor-detection-v0.1.0 \
  --baseline-source-dir skills/minor-detection \
  --dataset data/benchmark/val.jsonl \
  --max-rounds 1 \
  --max-samples 3 \
  --sample-strategy stratified \
  --sample-seed 42 \
  --workspace-root reports/skill_agent_loops \
  --execution-mode bypass \
  --timeout-sec 600
```

- Entry: `scripts/run_skill_iteration_loop.py`
- Dataset used: `data/benchmark/val.jsonl`
- Purpose: run the main Skill iteration loop with an agent participating in diagnosis and optimization
- Default requirement: `codex` must be installed and authenticated on your machine
- To switch to another vendor CLI, append the adapter arguments from the previous section

**Mode B: direct-runner mainline iteration**

```bash
python scripts/run_direct_iteration_loop.py \
  --baseline-version minor-detection-v0.1.0 \
  --baseline-source-dir skills/minor-detection \
  --refresh-baseline-version \
  --dataset data/benchmark/val.jsonl \
  --max-rounds 1 \
  --max-samples 5 \
  --sample-strategy stratified \
  --sample-seed 42 \
  --workspace-root reports/skill_direct_loops \
  --timeout-sec 600
```

- Entry: `scripts/run_direct_iteration_loop.py`
- Dataset used: `data/benchmark/val.jsonl`
- Purpose: run the direct-runner version of the mainline loop for Mode A / Mode B comparison

</details>

<details>
<summary><strong>5. Advanced developer workflow: description trigger-boundary flows</strong></summary>

<br/>

These commands are for trigger-boundary research and iteration rather than the first demo experience.
They are also written as smoke commands first, so you do not accidentally start with a full-dataset run.

**Description mainline: trigger-boundary optimization**

```bash
python scripts/run_trigger_description_iteration_loop.py \
  --baseline-version minor-detection-v0.1.0 \
  --baseline-source-dir skills/minor-detection \
  --refresh-baseline-version \
  --optimization-set data/trigger_eval/minor_detection_trigger_eval_v1_optimization_set.json \
  --final-validation-set data/trigger_eval/minor_detection_trigger_eval_v1_final_validation_set.json \
  --max-rounds 1 \
  --max-samples 4 \
  --sample-strategy stratified \
  --sample-seed 42 \
  --workspace-root reports/trigger_description_loops \
  --execution-mode bypass \
  --timeout-sec 600
```

- Entry: `scripts/run_trigger_description_iteration_loop.py`
- Optimization target: the `description` field in the frontmatter of `skills/minor-detection/SKILL.md`
- Datasets used:
  - `data/trigger_eval/minor_detection_trigger_eval_v1_optimization_set.json`
  - `data/trigger_eval/minor_detection_trigger_eval_v1_final_validation_set.json`
- Default requirement: `codex` must be installed and authenticated on your machine
- To switch to another vendor CLI, append the adapter arguments from the previous section

**Description side flow: standalone full smoke**

```bash
python scripts/run_trigger_eval.py \
  --version minor-detection-v0.1.0 \
  --dataset data/trigger_eval/minor_detection_trigger_eval_v1.json \
  --workspace reports/trigger_eval_runs \
  --max-samples 4 \
  --sample-strategy stratified \
  --sample-seed 42 \
  --execution-mode bypass \
  --timeout-sec 600
```

- Entry: `scripts/run_trigger_eval.py`
- Dataset used: `data/trigger_eval/minor_detection_trigger_eval_v1.json`
- Purpose: validate trigger judgment, Skill activation, and the full minor-detection JSON output
- Default requirement: `codex` must be installed and authenticated on your machine
- To switch to another vendor CLI, append the adapter arguments from the previous section

**Description final validation**

```bash
python scripts/run_trigger_description_validation.py \
  --version minor-detection-v0.1.0 \
  --dataset data/trigger_eval/minor_detection_trigger_eval_v1_final_validation_set.json \
  --workspace reports/trigger_description_validations \
  --max-samples 4 \
  --sample-strategy stratified \
  --sample-seed 42 \
  --execution-mode bypass \
  --timeout-sec 600
```

- Entry: `scripts/run_trigger_description_validation.py`
- Dataset used: `data/trigger_eval/minor_detection_trigger_eval_v1_final_validation_set.json`
- Purpose: run an independent validation pass on the final description version
- Default requirement: `codex` must be installed and authenticated on your machine
- To switch to another vendor CLI, append the adapter arguments from the previous section

</details>

<details>
<summary><strong>6. Tests and Common Arguments</strong></summary>

<br/>

Run tests:

```bash
python -m unittest discover -s test
```

Common arguments:

- `--max-rounds`
- `--max-samples`
- `--sample-strategy sequential|random|stratified`
- `--execution-mode sandbox|bypass`
- `--sandbox-mode read-only|workspace-write|danger-full-access`
- `--codex-model`
- `--agent-backend codex|cli`
- `--agent-cmd`
- `--agent-args-template`
- `--agent-model`
- `--timeout-sec`

</details>

<details>
<summary><strong>7. Shortest reproduction path</strong></summary>

<br/>

If your goal is simply to reproduce the project from GitHub and experience it end to end, use:

```bash
python -m pip install -r requirements.txt
export AIHUBMIX_API_KEY="your-api-key"
python -m streamlit run app_minor_detection.py
```

</details>

---

## Environment Variables

The bundled Skill mainly reads the following environment variables:

- `AIHUBMIX_API_KEY`
- `OPENAI_API_KEY`
- `MINOR_DETECTION_CLASSIFIER_BASE_URL`
- `MINOR_DETECTION_CLASSIFIER_API_KEY`
- `MINOR_DETECTION_CLASSIFIER_MODEL`
- `MINOR_DETECTION_EMBEDDING_BASE_URL`
- `MINOR_DETECTION_EMBEDDING_API_KEY`
- `MINOR_DETECTION_EMBEDDING_MODEL`

If classifier credentials are not configured, the runtime will not silently call an unknown remote endpoint. It will fail explicitly.

---

## Ethics and Usage Statement

<details>
<summary><strong>Please read before citing, deploying, or extending this project</strong></summary>

- This project is intended for minor protection, risk recognition, and product-safety governance, not for legal age verification.
- Dialogue-based minor detection is inherently probabilistic inference rather than factual identity confirmation.
- The project does not encourage using model outputs for punitive, discriminatory, or non-appealable automated decisions.
- High-risk actions, such as mode switching, account restrictions, or guardian linkage, should keep manual review and appeal mechanisms.
- The public portion of the dataset follows conservative boundaries and does not release information traceable to real individual identities.

</details>

---

## License

The code, data, and documentation in this repository are released under [CC BY-NC 4.0](LICENSE) (Attribution-NonCommercial 4.0 International). You may use them for research and other non-commercial purposes with attribution; please contact the authors for commercial use. The social-support portion of the dataset is derived from PsyQA, so its original license terms also apply.

---

## Citation

The paper behind this project has been accepted to the **AAAI-27** Main Technical Track. Until the official proceedings are online, please cite the arXiv version:

```bibtex
@misc{zhang2026implicitminordetectionmultiturn,
  title         = {Implicit Minor Detection from Multi-Turn Dialogue in High-Risk AI Interactions: A Constrained Self-Evolving LLM Harness},
  author        = {Xiaohan Zhang and Ying Zhao and Ruilin Guo and Xuanyuan Yu and Kaibo Huang and Yukun Wei and Zhongliang Yang and Linna Zhou},
  year          = {2026},
  eprint        = {2610.38546},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.38546}
}
```
