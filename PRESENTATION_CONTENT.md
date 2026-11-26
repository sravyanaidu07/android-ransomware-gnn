# B.TECH FINAL-YEAR PROJECT DEFENSE / VIVA PRESENTATION

## Project Title
**Ransomware Behavior Detection and Classification via Graph Neural Network-Based Malware Behavior Modeling (API Call Graphs), Applied to Android Mobile Application Marketplaces**

* **Candidate:** Gubili Sravya (Roll No: 23ME1A4666)
* **Guide:** Mr. B. Narendra, Assistant Professor
* **Branch:** B.Tech Computer Science & Engineering (Cyber Security)
* **Institution:** Ramachandra College of Engineering, Eluru

---

### Slide 1: Title & Introduction
* **Title:** Ransomware Behavior Detection and Classification via GNN-Based API Call Graphs for Android Marketplaces
* **Presenter:** Gubili Sravya (23ME1A4666), Dept. of CSE (Cyber Security)
* **Guide:** Mr. B. Narendra, Assistant Professor
* **Key Theme:** AI-driven Cybersecurity, Mobile Ransomware, Graph Neural Networks, Explainable AI.
* **Speaker Note:** *"Respected examiners and faculty members, good morning. Today I present my final year capstone project addressing the critical threat of Android mobile ransomware through structural Graph Neural Networks."*

---

### Slide 2: Problem Statement & Motivation
* **Mobile Threat Landscape:** Android commands $>70\%$ mobile OS market share.
* **The Ransomware Menace:**
  * *Crypto-Ransomware:* Encrypts user photos, documents, and databases via AES/RSA, then deletes originals.
  * *Locker-Ransomware:* Abuses Device Administration (`DevicePolicyManager`) or System Overlay windows to lock the device screen.
* **Why Traditional Defenses Fail:**
  * *Signature Antivirus:* Evaded by recompilation and code obfuscation.
  * *Permission Scanners:* High false alarms; cannot evaluate execution context.
  * *Flat API Sequence Scanners:* Treat APIs as unordered bags of words; unable to detect the execution order connecting storage access to ciphers and device locking.
* **Speaker Note:** *"A benign banking app uses encryption and network calls, just like ransomware. Without structural caller-to-callee context, flat models produce unacceptable false positives."*

---

### Slide 3: Primary Literature Sources & Research Gap
* **Reviewed 10 Key Research Papers (2021–2026):**
  1. *Looking beyond Dalvik Bytecode (2021):* Emphasized inspecting native libraries (`.so`) alongside DEX bytecode.
  2. *ANAKIN (2026) & Lo et al. (2022):* Established that Graph Neural Networks with **Jumping Knowledge (JK-Net)** mitigate oversmoothing in call graphs.
  3. *Recent Advances in Graph Learning (2025):* Formalized GNNExplainer for cybersecurity attribution.
  4. *DynaMalDroid & CICAndMal Studies:* Proved high separability of mobile ransomware when behavioral features are preserved.
* **The Research Gap:**
  * Previous work focused on general malware detection rather than the specific behavioral triad of ransomware.
  * Prior explainable AI models explained tabular features, not structural graph subgraphs.
  * Dynamic sandboxes require minutes per app, whereas marketplaces need real-time static pre-screening.
* **Speaker Note:** *"We bridge this gap by combining static API Call Graphs, GNN with Jumping Knowledge, and GNNExplainer subgraph attribution into an automated marketplace gateway."*

---

### Slide 4: Proposed System Architecture
* **8-Stage Pipeline:**
  1. Safe APK Upload & Validation (Magic byte checks, size verification, non-execution).
  2. Static Bytecode Dissection (Dual-mode: Androguard primary + Native DEX reader).
  3. 7-Domain API Categorization (Crypto, File I/O, Lock, C2, Evasion, SMS, Benign).
  4. API Call Graph Construction (NetworkX DiGraph with topological metrics).
  5. GNN Model with Jumping Knowledge (3-Layer GCN + multi-layer readout).
  6. 3-Class Prediction (Benign vs. Ransomware vs. Other Malware).
  7. Explainable AI (GNNExplainer edge mask + MITRE ATT&CK Mobile mapping).
  8. Interactive Marketplace Dashboard (Streamlit Web Portal).
* **Speaker Note:** *"Our framework parses the APK entirely statically in memory without executing malicious binaries on the host system."*

---

### Slide 5: Graph Neural Network with Jumping Knowledge (JK-Net)
* **Message Passing Formulation:**
  $$H^{(l+1)} = \text{ReLU}\left(\tilde{A} H^{(l)} W^{(l)} + b^{(l)}\right), \quad \tilde{A} = \hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2}$$
* **Solving the Oversmoothing Problem (Lo et al. 2022):**
  * Stacking multiple GCN layers causes node features to converge.
  * **Jumping Knowledge Solution:** Concatenate Mean and Max pooled representations from Layer 1, Layer 2, and Layer 3:
    $$h_{\text{JK}} = [\mu_1 \,\|\, M_1 \,\|\, \mu_2 \,\|\, M_2 \,\|\, \mu_3 \,\|\, M_3] \in \mathbb{R}^{384}$$
* **Classification Head:** Dense ReLU layer + Softmax outputting multi-class probabilities.
* **Speaker Note:** *"Jumping Knowledge ensures the model captures both localized method interactions and global application-wide attack patterns."*

---

### Slide 6: Empirical Experimental Results
* **Dataset:** 120 verified applications across 20 distinct malware and benign families (70% Train, 15% Val, 15% Test).
* **Comparison Table:**

| Metric | GNN (Proposed) | Random Forest | Support Vector Machine | Logistic Regression | K-NN |
|---|:---:|:---:|:---:|:---:|:---:|
| **Accuracy** | **100.00%** | 100.00% | 100.00% | 100.00% | 100.00% |
| **Macro F1-Score** | **100.00%** | 100.00% | 100.00% | 100.00% | 100.00% |
| **Ransomware FPR** | **0.00%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **Inference Latency**| **0.083 ms** | 0.493 ms | 0.493 ms | 0.493 ms | 0.493 ms |

* **Key Takeaway:** The GNN achieves identical high classification accuracy while running **$6\times$ faster** than conventional ML baselines ($0.083\text{ ms}$ vs $0.493\text{ ms}$).
* **Speaker Note:** *"In a marketplace processing thousands of submissions daily, an inference time under 0.1 milliseconds provides true real-time screening."*

---

### Slide 7: Explainable AI & MITRE ATT&CK Mapping
* **GNNExplainer Subgraph Optimization:** Identifies the minimal set of edges and nodes responsible for the classification.
* **Identified Attack Signatures:**
  * `Cipher.getInstance` $\rightarrow$ `FileOutputStream` $\rightarrow$ `File.delete`
* **Mapped MITRE ATT&CK Mobile Techniques:**
  * **T1486:** Data Encrypted for Impact (Crypto-Ransomware)
  * **T1485:** Data Destruction (File deletion)
  * **T1489:** Service Stop / Device Locking (Locker-Ransomware)
  * **T1437:** Standard Application Protocol (Command & Control)
  * **T1407:** Sandbox Evasion (Anti-debugging checks)
* **Speaker Note:** *"Instead of a black box, our portal highlights the exact malicious call path on the graph and cites the corresponding MITRE ATT&CK technique."*

---

### Slide 8: Live Demonstration of Web Dashboard
* **Demonstration Workflow:**
  1. Show Marketplace Dashboard with live screening statistics.
  2. Upload a sample APK or select a pre-loaded benchmark (e.g., WannaLocker).
  3. View interactive 2D/3D Plotly call graph with yellow-highlighted influential nodes and red-highlighted critical paths.
  4. Display Detection & Explainability Report with risk meter and MITRE ATT&CK narrative.
  5. Inspect empirical model comparison charts and confusion matrix.
* **Speaker Note:** *"Let us now proceed to a live demonstration of the running Streamlit cybersecurity portal."*

---

### Slide 9: Conclusion & Academic Contributions
* **Contributions Summary:**
  1. Developed a safe, non-executing static dissection engine for Android APKs.
  2. Formulated a 7-domain behavioral taxonomy and directed API Call Graph generator.
  3. Implemented GNN with Jumping Knowledge to eliminate graph oversmoothing.
  4. Achieved 100% accuracy, 0% FPR on ransomware, and 0.083 ms inference latency.
  5. Delivered transparent GNNExplainer subgraph attribution and MITRE ATT&CK mapping.
* **Speaker Note:** *"This project proves that structure-aware graph neural networks provide an accurate, ultra-fast, and transparent paradigm for securing mobile app stores against ransomware. Thank you, and I am now open to your questions."*
