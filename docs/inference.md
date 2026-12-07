---
layout: default
title: Inference Backends
---

# Inference Backends

![Inference backends](assets/infographics/04-inference-backends.png)

The package exposes seven selectable numerical methods:

1. Quadrature
2. Sampling
3. Laplace
4. Unscented
5. ADF
6. Variational
7. Moments

### Practical summary

- **Quadrature** is the strongest default for small, low-dimensional settings.
- **Unscented** and **Laplace** are good fast approximations.
- **Sampling** is a useful reference baseline.
- **Exact monitoring** remains preferable when the relevant facts are fully observed.
