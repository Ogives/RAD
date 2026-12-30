# Response-guided ansatz design

*Can a wave packet grow taller while it spreads?*

A Gaussian of fixed mass must narrow as its peak rises. Yet under the focusing nonlinear Schrödinger equation, a packet starting from that very Gaussian can initially grow taller **and** wider. Choosing a shape has already answered a question we meant to ask the equation.

**Response-guided ansatz design (RAD)** starts with a measurement. Identify a motion the ansatz excludes and use the governing equations to calculate its effect on that measurement. The result can suggest a better shape, or a different place to put the collective coordinates.

| Reading route | Manuscript | Further details |
| --- | --- | --- |
| Tutorial | [**Before You Evolve an Ansatz**](./Before_You_Evolve_an_Ansatz.pdf) | Appendices A–F |
| I · One pulse | [**From shape to source: Response-guided ansatz design for radiating internal solitary waves**](./I_PRE.pdf) | [Supplement I](./I_PRE_SM.pdf) |
| II · A pair | [**How shear selects localised pairs of mode-2 internal waves**](./II_JFM.pdf) | [Supplement II](./II_JFM_SM.pdf) |

## Two ways to follow the same short wave

A mode-2 internal wave in shear can emit a shorter mode-1 wave that travels at the same phase speed. Paper I follows its influence back to the pulse. Paper II asks how two pulses can use it to travel together. **Either paper can be read independently.**

```mermaid
flowchart TD
    T["Tutorial · Which motions matter?"]
    T -->|"§§ 14–20"| A["I · Release one pulse"]
    T -->|"§ 21"| B["II · Find a travelling pair"]
    A --> S["Localised source"]
    S -->|Emission| W["Propagating field"]
    W -->|Feedback| S
    B -->|Outside the pair| C["Cancel the wake"]
    B -->|Between the pulses| D["Balance the stress"]

    classDef tutorial fill:#2E66C0,stroke:#3771CC,stroke-width:2px,color:#FFFFFF
    classDef paper fill:#DFECFF,stroke:#3676CE,stroke-width:1.5px,color:#103E78
    classDef mechanism fill:#F3F8FF,stroke:#638CC2,stroke-width:1px,color:#19395D
    class T tutorial
    class A,B paper
    class S,W,C,D mechanism
    linkStyle default stroke:#5B7FA8,stroke-width:1.5px
```

### Tutorial · What has the shape already decided?

In **§§ 1–7**, the optimal Gaussian projection gets the initial width acceleration exactly right and can still get the sign wrong at the crest. In **§§ 8–13**, the discarded phase motion picks out the second of two source shapes in a moving frame. Free propagation supplies an analytic memory kernel.

Look at **Table 4** before reading the explanation. Adding a quadratic phase or changing the second shape alone makes the Gaussian prediction worse. Together they cut the error by almost an order of magnitude. **§§ 14–22** take the method into stratified water.

**Try the wave-packet experiment** · [Run the example](./examples/nls/README.md) · [Read the Python script](./examples/nls/demo.py)

Give the probe a quadratic phase. How much of that motion should you subtract from the second input? Run both packets from Table 4, try a half correction, then change what the detector measures. Run `python demo.py` in `examples/nls/` with NumPy and SciPy. The script also checks the fixed Gaussian model against its analytic memory kernel.

*The public example covers selected NLS calculations from the tutorial. The research data and codes referred to in Papers I and II are separate from this repository.*

### I · Which past emissions still move the crest?

In **Fig. 1**, a wave retains 99.93% of its height over 804 m. Its upper lobe leads at the crest and trails at the shoulders.

**§§ II–IV** trace a small imbalance in the initial wave through the incompressible flow it drives. The resulting acceleration lies outside the tangent space of the stationary ansatz. Four local deformations recover the first overtaking, then put the wrong crest ahead.

**§§ V–VI** assign a few coordinates to the local interaction that emits and scatters waves. The fluid carries the entire propagation history. In **Fig. 8** we shorten the memory available to the pulse while letting every emitted wave keep travelling.

### II · Can radiation hold two pulses together?

Two pairs differ in spacing by just **9 mm over 649 m**, yet the velocity jumps across their shear layers differ by a factor of **317**.

**§§ 2–3** use scattering by one pulse to find the spacings at which two wakes cancel outside the pair. The short wave left in the gap must balance the stress of the overlapping tails. In **Supplement II, Fig. S1**, shifting one pulse by half a wavelength turns cancellation into near doubling.

**§§ 4–5** uncover a second cancellation, *within each pulse*. At a critical shear thickness, different layers cancel one another’s first-order emission. The leading radiation is now cubic in shear strength. **§§ 6–7** test the predicted pairs against the full travelling-wave equation and follow their relative motion after release.

## Three comparisons to read side by side

| Question | Tutorial | Research calculation |
| --- | --- | --- |
| Choose ten shapes from the same data. Can a source prediction beat the best instantaneous field fit? | § 19, Table 7 | Paper I § VI.A, Fig. 6 · Supplement I, Table S12 |
| When the dynamics change, should we choose the shapes again? | §§ 13 and 20, Tables 4 and 8 | Paper I § VI.D, Table II |
| Can a small discarded component reverse a prediction? | §§ 3 and 21, Fig. 11 | Paper II § 5.2 · Supplement II, Fig. S5 and Table S7 |

The quadratic phase captures **86%** of the squared norm of the Gaussian packet’s nonuniform phase motion. The remainder leaves the initial width acceleration unchanged but reverses the prediction at the crest. In the internal wave, one vertical mode captures **96.3%** of the squared norm of the second-order deformation. The remaining modes reverse the sign of *the deformation’s contribution* to cubic emission.

## Where Gardner–Q enters

Gardner–Q (Paper I, Ref. [5]) uses one horizontal envelope at every depth and evaluates the buoyancy restoring force by direct quadrature. The **Gardner envelope hierarchy (GEH)** gives successive envelopes independent vertical profiles so the shoulders can broaden differently with depth.

GEH supplies the initial wave in Paper I (§ II). In Paper II it describes the isolated pulse (§ 2.2), while a separate scattering calculation lets the short wave extend beyond the pulse (§ 2.3). RAD provides a way to test what such a construction leaves out and decide what to try next.

The companion wave-generation study (Paper I, Ref. [6]) takes Gardner–Q into a numerical tank. **Supplement I, § S1, Fig. S1** revisits its first-mode case G and adds a three-envelope wave under the same conditions.

## Copyright and citation

The [NLS teaching example](./examples/nls/) is available under the [MIT License](./examples/nls/LICENSE). This permission covers the code and documentation inside that directory only.

**Manuscripts and supplements**  
Copyright © 2026 Longyuan Zhang. All rights reserved.

The manuscripts and supplementary materials in this
repository are made publicly available for scholarly
reading, discussion and citation.

Please cite the individual manuscripts when referring
to their specific results, and the RAD collection when
referring to the research programme as a whole.

No additional permission for redistribution, adaptation
or commercial use is granted, except where permitted
by applicable law or separately authorised by the
copyright holder.
