---
title: Home
---

<div class="pymbtsa-hero" markdown>

<img src="assets/logo-full.png" alt="pyMBTSA" width="160">

<p class="pymbtsa-tagline">Open-source simulation of MBTSA for CO₂ capture</p>

<p class="pymbtsa-lead">pyMBTSA is an open-source starting point for simulating moving
bed temperature swing adsorption (MBTSA), built on
<a href="https://github.com/jax-ml/jax">JAX</a> and
<a href="https://github.com/patrick-kidger/diffrax">Diffrax</a>. The code, the input files
and the verification procedure are public, so that others can reproduce a case and build
on it, adding sorbents, correlations, zones or gas species without starting over.</p>

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[See the full cycle](examples/full-cycle.md){ .md-button }

</div>

## What is MBTSA

Moving bed temperature swing adsorption (MBTSA) captures CO₂ from flue gas in a single,
continuous unit. Instead of switching fixed beds between adsorption and regeneration, the
adsorbent circulates through the unit as a moving bed: it flows down a column
countercurrent to the gas, takes up CO₂ in the cold section, releases it as a concentrated
stream in the heated section, and returns to the top ready to capture again. Capture and regeneration run at the same time, the unit
operates at steady state, no bed is heated and cooled over and over, and the regeneration
can be driven by low-temperature heat. The price of this continuity is coupling: every zone
depends on all the others, so a model has to follow the adsorbent around
[the entire loop](getting-started/mbtsa-cycle.md), which is what pyMBTSA does.

## Library structure

Each block of the figure is a folder of the library;
[Code organization](reference/code-organization.md) lists the modules inside each one.

![Structure of pyMBTSA](assets/library-overview.png)

## Why pyMBTSA

<div class="grid cards" markdown>

-   :material-sync:{ .lg .middle } **The complete cycle, or one zone alone**

    ---

    Run the full cycle to its cyclic steady state, or any zone alone. Study or debug
    [the adsorption or the desorption](examples/single-zone.md) on its own.

-   :material-chip:{ .lg .middle } **Same code on CPU and GPU**

    ---

    JAX compiles each zone once and runs it on CPU or GPU. The input file stays the same.

-   :material-scale-balance:{ .lg .middle } **Every result can be checked**

    ---

    Every run reports how well its mass and energy balances close. A mesh study (GCI) shows
    how much a result depends on the mesh.

-   :material-file-cog:{ .lg .middle } **Adaptable through one input file**

    ---

    The whole case is one YAML file. To change the sorbent, the unit or the zones, edit the
    file, not the code.

-   :material-book-check:{ .lg .middle } **A published case, ready to run**

    ---

    The five-zone unit of Mondino et al. (2022) comes ready to run. Reproduce it, or use it
    as a template.

-   :material-open-source-initiative:{ .lg .middle } **Open source, in Python**

    ---

    Every equation can be read, changed and extended. Runs can be tracked in ClearML.

</div>

## Where to go next

<div class="grid cards" markdown>

-   **Getting started**

    Install the library and run your first case.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

-   **Manual**

    The model, how the zones are coupled, the numerical method and its verification.

    [:octicons-arrow-right-24: Manual](manual/index.md)

-   **Examples**

    A single zone, the full cycle, a mesh study, CPU and GPU.

    [:octicons-arrow-right-24: Examples](examples/index.md)

-   **Reference**

    Every field of the input file, and the API.

    [:octicons-arrow-right-24: Reference](reference/input-file.md)

</div>

## What pyMBTSA models

- **Five zones:** adsorption, preheating, desorption, precooling and cooling.
- **1D model:** gas and solid phases along the height, with axial dispersion, and the
  exchanger wall and fluid where the zone has one.
- **Adsorption:** multicomponent, for CO₂, N₂ and optionally H₂O, with Virial or Sips
  isotherms and LDF kinetics.
- **[Correlations](library/correlations.md):** gas–particle and wall heat transfer, axial
  dispersion and conduction, and pressure drop, each with a choice of literature
  correlations.
- **[Exchangers](library/equipment.md):** tubes or plates, with water or oil.
- **[Numerics](manual/numerical-method.md):** finite differences or finite volumes with a
  flux limiter, uniform or refined meshes, and adaptive implicit integrators.
