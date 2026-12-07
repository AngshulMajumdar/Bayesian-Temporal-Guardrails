"""Optional pretrained CPU NLI adapter. Requires pip install '.[nli]'.

The score is raw NLI entailment softmax, NOT a calibrated probability.
Do not pass classifier scores to the Bayesian monitor without fitting
HistogramLikelihood on an independent labeled calibration sample.
"""

class NLIExtractor:
    def __init__(self, model_name="cross-encoder/nli-MiniLM2-L6-H768"):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as exc:
            raise ImportError("Install optional dependencies: pip install '.[nli]'") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).cpu().eval()
        labelmap = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        # Config should name the entailment label explicitly.
        self.entailment_index = next((i for name, i in labelmap.items() if 'entail' in name and 'not' not in name), None)
        if self.entailment_index is None:
            raise ValueError("Model config has no unambiguous entailment label")

    def score(self, text: str, proposition: str) -> float:
        inputs = self.tokenizer(text, proposition, return_tensors="pt", truncation=True, max_length=384)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            return float(self.torch.softmax(logits, dim=-1)[0, self.entailment_index])
