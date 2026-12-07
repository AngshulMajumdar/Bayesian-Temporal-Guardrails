# Calibration caveats

Structured tool and permission events can be monitored exactly. If an event is an uncertain inference from a classifier/encoder, the Bayesian monitor must be given the **likelihood of the observed score conditioned on latent event truth**, not an uncalibrated confidence number treated as a probability.

The frozen BARRED repetition experiments in the prior v0.5 release showed weakly fitted Beta and autoregressive Beta observation models performed *worse* than a simple conversation-level sigmoid calibrated only for complete-dialogue classification. The latter is not a per-turn event likelihood and cannot be repurposed for arbitrary temporal formulas. This product retains those adapters as research components but does not enable their autonomous enforcement on new semantic events without independent detector calibration. Credible intervals from a model are not distribution-free risk guarantees.

For the agentic-RAG experiment included with this product, a separate **synthetic** Beta score sensor is applied to event flags drawn from recorded tool traces; the likelihood family is correctly specified by construction. The positive calibration result must not be cited as proof of performance under real security-detector shift, correlated errors, or unforeseen adversarial inputs.
