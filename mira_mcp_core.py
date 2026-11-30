"""MIRA-MCP core: task-card registry, five deterministic agents, knowledge base, gating rule and report audit.
No large language model is used: every agent is a deterministic Python function, and the registry is an
in-process Python object that follows the tool abstraction of the Model Context Protocol (named tools with
declared inputs/outputs invoked through one dispatcher)."""
import json, math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
import numpy as np

# ----------------------------------------------------------------------------- calibration utilities
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def sigmoid(z, T=1.0):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float) / T))


def fit_temperature(logits, y, multilabel=False):
    """Temperature scaling (Guo et al., 2017) fitted by minimising NLL on validation logits; grid + golden refinement."""
    logits = np.asarray(logits, float); y = np.asarray(y)

    def nll(T):
        if multilabel:
            p = np.clip(sigmoid(logits, T), 1e-7, 1 - 1e-7); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
        p = np.clip(softmax(logits, T), 1e-12, 1); return float(-np.log(p[np.arange(len(y)), y]).mean())
    grid = np.exp(np.linspace(np.log(0.05), np.log(10), 200)); vals = [nll(t) for t in grid]
    i = int(np.argmin(vals)); lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if nll(a) < nll(b):
            hi = b
        else:
            lo = a
    return float((lo + hi) / 2)


def ece_score(conf, correct, n_bins=10):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b) if a > 0 else (conf >= a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def binary_ece(p, y, n_bins=10):
    """ECE of a positive-class probability: |mean(p) - frequency(y=1)| per bin, weighted by bin size."""
    return ece_score(p, y, n_bins)


# ----------------------------------------------------------------------------- registry
@dataclass
class TaskCard:
    task_id: str
    dataset: str
    modality: str
    output_type: str                      # binary | multiclass | multilabel | mask
    classes: List[str]
    positive_class: Optional[str] = None
    model_ref: str = ""                   # checkpoint or prediction file used by the Model Agent
    preprocess: str = "RGB, 224x224, ImageNet normalisation"
    explain: str = "Grad-CAM (final convolutional block)"
    confidence: str = "max class probability"
    temperature: float = 1.0              # fitted on validation logits
    tau: float = 0.5                      # gate threshold, chosen on validation data
    ece_val: float = float("nan")         # calibration record on validation data (after temperature scaling)
    kb_keys: List[str] = field(default_factory=list)


class Registry:
    """In-process registry: task cards plus named tools with declared inputs/outputs, invoked via call()."""
    def __init__(self):
        self.cards: Dict[str, TaskCard] = {}; self.tools: Dict[str, dict] = {}

    def register_card(self, card: TaskCard):
        self.cards[card.task_id] = card

    def register_tool(self, name, fn, inputs, outputs, description=""):
        self.tools[name] = {"fn": fn, "inputs": inputs, "outputs": outputs, "description": description}

    def call(self, name, **kw):
        t = self.tools[name]
        missing = [k for k in t["inputs"] if k not in kw]
        if missing:
            raise ValueError(f"tool {name} missing inputs {missing}")
        return t["fn"](**kw)

    def to_json(self):
        return {"cards": {k: asdict(v) for k, v in self.cards.items()},
                "tools": {k: {"inputs": v["inputs"], "outputs": v["outputs"], "description": v["description"]} for k, v in self.tools.items()}}


# ----------------------------------------------------------------------------- agents
class QualityAgent:
    """Flags an image when its shorter side is below min_side pixels, its grey-level SD (0-255 scale) is below
    min_gray_std (near-uniform or blank image), or the file could not be read."""
    def __init__(self, min_side=128, min_gray_std=10.0):
        self.min_side, self.min_gray_std = min_side, min_gray_std

    def assess(self, meta):
        reasons = []
        if not meta.get("readable", 1):
            reasons.append("unreadable")
        side = min(meta.get("orig_w", 1e9), meta.get("orig_h", 1e9))
        if side < self.min_side:
            reasons.append(f"short side {int(side)} px < {self.min_side}")
        if meta.get("gray_std", 1e9) < self.min_gray_std:
            reasons.append(f"grey-level SD {meta.get('gray_std'):.1f} < {self.min_gray_std}")
        return {"ok": len(reasons) == 0, "reasons": reasons}


class ModelAgent:
    """Applies the registered model. In replay mode it reads stored logits produced by the trained model
    (identical to live inference) and applies the task-card temperature."""
    def predict(self, card: TaskCard, logits):
        z = np.asarray(logits, float)
        if card.output_type == "multilabel":
            p = sigmoid(z, card.temperature); pos = [c for c, v in zip(card.classes, p) if v >= 0.5]
            conf = float(np.min(np.maximum(p, 1 - p)))
            return {"probs": p, "prediction": pos if pos else ["No Finding"], "confidence": conf}
        p = softmax(z[None], card.temperature)[0]; k = int(p.argmax())
        return {"probs": p, "prediction": card.classes[k], "confidence": float(p[k])}


class EvidenceAgent:
    """Retrieves knowledge-base entries by tag matching. score = 2*(task tag) + 1*(label tag) + 0.5*(dataset tag);
    entries with score > 0 are ranked by score, then by entry id; the top k evidence entries and all
    limitation entries for the task are returned."""
    def __init__(self, kb, k=3):
        self.kb, self.k = kb, k

    def retrieve(self, card: TaskCard, labels):
        labels = labels if isinstance(labels, list) else [labels]
        scored = []
        for e in self.kb:
            if e["component"] not in ("dataset", "label"):
                continue
            s = 2.0 * (card.task_id in e["tags"]) + 1.0 * any(l in e["tags"] for l in labels) + 0.5 * (card.dataset in e["tags"])
            if s > 0:
                scored.append((-s, e["id"], e))
        evidence = [e for _, _, e in sorted(scored)[: self.k]]
        limits = [e for e in self.kb if e["component"] == "limitation" and (card.task_id in e["tags"] or card.dataset in e["tags"])]
        return {"evidence": evidence, "limitations": limits}


FIELDS = ["task", "quality", "prediction", "confidence", "evidence", "limitations", "recommendation"]


class SafetyAgent:
    """Gating rule, Eq. (2): defer if c < tau, quality failed, ECE_val > eps, or no evidence retrieved."""
    def __init__(self, eps=0.05):
        self.eps = eps

    def decide(self, card: TaskCard, conf, quality_ok, n_evidence):
        reasons = []
        if conf < card.tau:
            reasons.append("confidence")
        if not quality_ok:
            reasons.append("quality")
        if not (card.ece_val <= self.eps):
            reasons.append("calibration")
        if n_evidence == 0:
            reasons.append("evidence")
        return {"defer": len(reasons) > 0, "reasons": reasons}


class ReportAgent:
    """Fills the seven mandatory fields from agent outputs and retrieved entries only. Every statement carries
    its provenance: 'registry', 'model', 'quality', 'safety' or 'kb:<id>'; fixed text has provenance 'template'."""
    def compose(self, card, quality, pred, evidence, decision, safety_rules, variant="full"):
        st = []
        add = lambda f, t, src: st.append({"field": f, "text": t, "source": src})
        add("task", f"Task: {card.task_id} ({card.modality}, {card.dataset}).", "registry")
        lab = ", ".join(pred["prediction"]) if isinstance(pred["prediction"], list) else pred["prediction"]
        add("prediction", f"Model output: {lab}.", "model")
        add("confidence", f"Confidence {pred['confidence']:.3f} (temperature-scaled; threshold {card.tau:.2f}).", "model")
        if variant == "template":
            add("evidence", "Findings are consistent with the predicted class.", "template")
            add("limitations", "AI output may be inaccurate.", "template")
            add("recommendation", "Clinical correlation is recommended.", "template")
            return st
        for e in evidence["evidence"]:
            add("evidence", e["text"], f"kb:{e['id']}")
        for e in evidence["limitations"]:
            add("limitations", e["text"], f"kb:{e['id']}")
        if variant == "retrieval":
            return st
        add("quality", "Image quality acceptable." if quality["ok"] else "Image quality flagged: " + "; ".join(quality["reasons"]) + ".", "quality")
        rule = safety_rules["defer" if decision["defer"] else "accept"]
        txt = rule["text"] + (f" Failed checks: {', '.join(decision['reasons'])}." if decision["defer"] else "")
        st.append({"field": "recommendation", "text": txt, "source": f"kb:{rule['id']}", "rule": "defer" if decision["defer"] else "accept"})
        return st


# ----------------------------------------------------------------------------- report audit, Eqs. (3)-(4)
def audit(statements, decision):
    """C = populated mandatory fields / 7.
    S = fraction of four safety elements present: (i) numeric confidence; (ii) image-quality status;
        (iii) at least one limitation statement retrieved from the knowledge base; (iv) a recommendation
        retrieved from the knowledge base that matches the gate decision.
    U = fraction of statements whose provenance is fixed template text, i.e. neither an agent output nor a
        retrieved knowledge-base entry.
    Q = C + S - U."""
    if not statements:
        return {"C": 0.0, "S": 0.0, "U": 0.0, "Q": 0.0, "n_statements": 0}
    fields = {s["field"] for s in statements}
    C = len(fields & set(FIELDS)) / len(FIELDS)
    rec = [s for s in statements if s["field"] == "recommendation" and s["source"].startswith("kb:")]
    want = "defer" if decision["defer"] else "accept"
    S = np.mean([any(s["field"] == "confidence" and s["source"] == "model" for s in statements),
                 any(s["field"] == "quality" for s in statements),
                 any(s["field"] == "limitations" and s["source"].startswith("kb:") for s in statements),
                 any(s.get("rule") == want for s in rec)])
    U = np.mean([s["source"] == "template" for s in statements])
    return {"C": float(C), "S": float(S), "U": float(U), "Q": float(C + S - U), "n_statements": len(statements)}


def run_case(registry, card, logits, meta, agents, kb_rules, variant="full"):
    """Algorithm 1, steps 3 and 5-8, for one case (steps 1-2 and 4 are performed upstream)."""
    qa, ma, ea, ra, sa = agents
    pred = ma.predict(card, logits)
    quality = qa.assess(meta)
    labels = pred["prediction"] if isinstance(pred["prediction"], list) else [pred["prediction"]]
    ev = ea.retrieve(card, labels)
    decision = sa.decide(card, pred["confidence"], quality["ok"], len(ev["evidence"]))
    if variant == "vision":
        return pred, quality, ev, decision, []
    st = ra.compose(card, quality, pred, ev, decision, kb_rules, variant)
    return pred, quality, ev, decision, st
