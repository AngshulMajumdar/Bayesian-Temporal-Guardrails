---
layout: default
title: Architecture
---

# Architecture

## System overview

![Overview](assets/infographics/01-overview.png)

The architecture separates **trusted structured events** from **uncertain observations**.

- Use **exact monitoring** when events are known.
- Use **Bayesian monitoring** when observations are noisy or latent.
- Route decisions to **allow**, **block**, **review**, or **audit**.

## Continuous observation pipeline

![Continuous observation pipeline](assets/infographics/05-continuous-observation-pipeline.png)

The current release supports continuous detector scores, observation-likelihood modeling, posterior risk estimation, and temporal logic enforcement.

## Repository and packaging map

![Repository and docs map](assets/infographics/02-repository-docs-map.png)
