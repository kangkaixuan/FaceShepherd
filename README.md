# FaceShepherd-Reinforcing-Face-Forgery-Detection-via-Attribute-aware-Process-Rewards
This repository presents the experimental results and implementation for our paper FaceShepherd: Reinforcing Face Forgery Detection via Attribute-aware Process Rewards. Our work addresses the critical need for interpretable deepfake detection methods while reducing hallucinations through Progress Reward Model.

We propose FaceShepherd, a fine-grained process supervision framework for face forgery detection using MLLMs. The framework comprises two main stages: (i) structured data annotation, which involves wrapping the original CoT with attribute-specific tags (\textit{e.g.},\texttt{<skin>}, \texttt{<hair>},\texttt{<quality>}) to enable structured and interpretable forensic reasoning for Supervised Fine-Tuning (SFT); (ii) semantic decoupling process supervision, where a specialized process reward model independently evaluates each attribute aspect, thereby precisely identifying and correcting reasoning errors that coarse-grained outcome rewards fail to detect.
<img width="475" height="247" alt="image" src="https://github.com/user-attachments/assets/18466d2b-ab4b-47f8-8c2f-639f35d78cf5" />
AttrForensics via Semantic Attribute Auditing (SAA)
We build AttrForensics from MS-UFAD in three steps: (1) statistical analysis of the dataset to extract all semantic attributes, then keep the top-30 most frequent, forensic-expert-verified attributes that cover >80% of the original attribute distribution (reverse coverage check); (2) InternVL2.5-38B assigns each reasoning sentence to an attribute-level tag using the keyword lexicon, wrapping matched content in XML-style tags (e.g., <skin>) and unmatched content in <general>; (3) the resulting structured CoT is used for SFT cold-start of InternVL3-8B (π_base) so the model learns the tag schema before GRPO.
<img width="988" height="464" alt="image" src="https://github.com/user-attachments/assets/382da319-397a-4c57-a78c-594c68a90a8b" />

## 📈 Experimental Analysis & Training Dynamics

We provide in-depth analyses of the training curves and detection metrics to ensure transparency and reproducibility.

### 1. Detection Performance & DET Curves (ISO/IEC 30107-3)
To provide a comprehensive evaluation beyond Accuracy, we report standard biometric presentation attack detection metrics on the full test set (e.g., 53,272 images).

**DET Curve Analysis:**
<img width="1620" height="1380" alt="det" src="https://github.com/user-attachments/assets/beb99af6-2ad1-4536-a80c-d13cbdde0031" />
<img width="1620" height="1380" alt="roc" src="https://github.com/user-attachments/assets/453a9318-d482-48ca-8e5d-d6922695f5c2" />


- **DET Curve & EER:** As shown in the DET plot, FaceShepherd achieves the lowest **EER of 0.1124**, outperforming both the SFT baseline (0.1413) and Veritas (0.1311). The curve clearly shifts toward the bottom-left corner, demonstrating superior overall separability between real and fake images.
- **APCER vs. BPCER Trade-off:** While FaceShepherd achieves the lowest **ACER (0.1073)** and **APCER (0.0726)**, it incurs a slightly higher BPCER (0.1419). In forensic settings, missing a forged face (APCER) poses a much higher security risk than falsely flagging a genuine one (BPCER). Our method successfully biases the model toward this desirable, security-first trade-off.

### 2. Completion Length & Reasoning Coverage
**Completion Length Curve Analysis:**
<img width="1245" height="602" alt="completion_length" src="https://github.com/user-attachments/assets/4e9e5987-0b01-4dbc-a02d-00ea0f288f24" />
<img width="1245" height="574" alt="grad_norm" src="https://github.com/user-attachments/assets/ed5c3d27-262d-488e-8efe-7576ff241f18" />
<img width="1245" height="574" alt="learning_rate" src="https://github.com/user-attachments/assets/3233f1ae-d6a2-45bd-9668-034bfe2ba8aa" />
<img width="1245" height="602" alt="loss_gradnorm_overlay" src="https://github.com/user-attachments/assets/dec0c43a-350a-484b-a951-510ebc1f328d" />

- **Trend:** During GRPO training, the mean completion length steadily increases from ~250 tokens to ~2,700 tokens (and max length to ~3,800 tokens). This indicates that the model is actively learning to generate longer, more comprehensive Chain-of-Thought (CoT) audits rather than collapsing to short, superficial answers.
- **Effect of `R_covn` and `R_exp`:** This length increase aligns directly with our structural rewards. By encouraging broader attribute coverage and exploration (tags per image increase by **47%**, from 3.74 to 5.50), the model effectively avoids over-relying on single obvious artifacts.

### 3. Training Convergence of Reward Components
*(Release the reward curve plots here in the repo)*
<img width="1245" height="574" alt="reward_pattern" src="https://github.com/user-attachments/assets/cd187dfc-5e67-4282-91e8-9f4827166ed2" />
<img width="1245" height="574" alt="reward_forensic_orm" src="https://github.com/user-attachments/assets/7983f0cd-3185-45be-9c7e-a0a8dffc2565" />
<img width="1245" height="574" alt="reward_multireason_format" src="https://github.com/user-attachments/assets/65819f8f-af22-43af-ad03-eb9e105ee692" />
<img width="1245" height="574" alt="reward_total" src="https://github.com/user-attachments/assets/26cb0b9c-e4d7-47fa-a127-b966f2d4b491" />
<img width="1245" height="602" alt="reward_std_components_overlay" src="https://github.com/user-attachments/assets/191b6cad-27f8-43bc-ad95-03e54a9439f6" />

- **Pattern & Format Reward:** Stabilizes at a high level (Pattern reward ~0.978, Format reward ~0.981), ensuring the model adheres to the required XML-style tag output structure.
- **Forensic Reward:** The forensic reward climbs from ~2 (SFT baseline) to **15.7** and plateaus after ~600 steps. This jump indicates the model successfully internalizes fine-grained process supervision, transitioning from generating hallucinated anomalies to conducting accurate, attribute-level forensic audits.

---

## 🛠️ Ablation Studies

### SFT vs. FaceShepherd
| Metric | SFT (ours) | FaceShepherd | Description |
| :--- | :---: | :---: | :--- |
| **Tags per image** | 3.74 | **5.50** | Reward encourages broader coverage (`R_covn` + `R_exp`). |
| **Anomaly in "real" tags (rand1000)** | 3.39% | **2.04%** | `R_logic` + `R_hallu` penalize self-contradictions. |
| **Cross-Forgery Accuracy** | - | **93.2%** | *Removing `R_forensic` drops accuracy by 4.2%.* |

### Reasoning Quality & Hallucination Evaluation

Accuracy alone does not guarantee reasoning faithfulness. Automated script metrics and LLM-Judge (Qwen/DeepSeek with a 5-point rubric) evaluations confirm:
- **Logic Conflict Rate Reduction:** FaceShepherd halves the share of anomaly-asserting `<tag>` blocks inside "real" verdicts (e.g., rand1000: `3.39% -> 2.04%`, cc1000: `4.24% -> 2.05%`), and reduces sample-level conflict rates (rand1000: `11.8% -> 10.5%`).
- **Hallucination Rate:** LLM-Judge evaluation shows FaceShepherd matches Veritas in reasoning quality but achieves a substantially lower hallucination rate.

---

## ⚙️ Training Configuration & Reproducibility

### Data Splitting & Isolation
- **SFT Dataset:** `SFT_36k` from AttrForensics.
- **GRPO Dataset:** `PGRPO_8k` from AttrForensics. *Note: Only 4,544 samples with valid CoT annotations are used for RL training, as the exploratory reward requires a ground-truth reference to score out-of-GT dimensions. The remaining 3,456 samples are excluded to prevent reward noise. This data efficiency (57%) highlights the effectiveness of process supervision.*
- **Cross-Forgery Test Set:** Strictly isolated from training. Training includes 3 forgery types (FS, FR, EFG), while the Cross-Forgery test includes 5 unseen types (relighting, restoration, generative face swapping, attribute editing, personalization).

### Reward Function Details
We explicitly clarify the signs, magnitudes, and normalization rules for all reward components. Each term is scaled and clipped before being summed for GRPO aggregation.

| Symbol | Value | Meaning |
| :--- | :---: | :--- |
| $w_{cls}$ | 6.0 | Base reward for correct final classification |
| $w_{sim}$ | 4.0 | Semantic similarity weight for $R_{align}$ |
| $p_{conflict}$ | **-10.0** | **Veto-style logic-conflict penalty (Negative sign explicitly enforced)** |
| $\omega_{miss}$ | **-2.0** | **Missing-dimension penalty per omitted GT attribute (Negative)** |
| $R_{exp}$ | 0.8 | Exploratory reward for auditing an out-of-GT dimension as normal |
| $R_{hallu}$ | -1.5 | Hallucination penalty for flagging a non-existent anomaly |
| Format | -2.0 | Format penalty (malformed / missing tags) |


