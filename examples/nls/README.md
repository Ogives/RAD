# Before You Evolve an Ansatz

**[Tutorial, Parts I and II](../../Before_You_Evolve_an_Ansatz.pdf) · [Experiment script](demo.py) · [Numerical checks](checks.py)**

Can a wave packet grow taller while it spreads? Give a Gaussian approximation the right width acceleration and watch it get the sign wrong at the crest. Keep the function it discarded. We will need it when we choose a second source shape.

## Run the experiments

Use Python 3.10 or later. From the root of the RAD repository, run

```sh
cd examples/nls
python -m pip install numpy scipy
python demo.py
```

The script prints the results in the terminal. Each calculation starts from a prescribed wave. No reference files, downloads or graphical display are needed to run the examples.

You can also run just one experiment from this directory.

| Command | Question | Tutorial |
| --- | --- | --- |
| `python demo.py launch` | What does the width miss? Can a history calculation predict the same centre as a field solver? | §§2–3, 9, 12 |
| `python demo.py table` | Which combination of probe and input matches the launch, and which wins at time 3? | §13, Table 4 |
| `python demo.py theta` | What if we subtract only half the motion of the probe? | Appendix E, extra experiment |
| `python demo.py theta --theta 0.25` | Try a quarter correction and compare it with both endpoints. | Appendix E |
| `python demo.py custom` | Does your second input actually change the space? | §§9, 12 |
| `python checks.py` | Do the results agree with the manuscript? | Table 4 and Appendices C–E |

### Optional figures

If you want the five pairs of plots, run

```sh
python -m pip install matplotlib
python demo.py --plots
```

The plots are saved as PNG files in `plots/` under your working directory. Running the same plots again replaces those images. For just the Gaussian error decomposition, use `python demo.py theta --theta 0.75 --plots`. All plotting code lives in [figures.py](figures.py).

## Follow the calculation

The dimensionless focusing cubic nonlinear Schrödinger equation is

$$
w_s=i(w_{yy}+\alpha |w|^2w),\qquad w(y,0)=g(y),\qquad \alpha=2.56.
$$

We release a Gaussian $g=e^{-y^2}$ and a hyperbolic secant $g=\mathrm{sech}(y)$ with zero initial chirp. [reference.py](reference.py) advances the full NLS and the constrained RONS approximation independently.

### 1. Ask two instruments

Start with `python demo.py launch`. Both readings rise in the NLS solution. The Gaussian approximation gets the initial second moment acceleration right but sends the centre down. At fixed mass, its peak and width already obey $P^2\sigma=\mathrm{const}$.

The quadratic phase captures 86.03% of the squared norm of the nonuniform phase motion. The residual contributes zero to the second moment acceleration. At the crest the same residual contributes $+6.620$, enough to reverse the fitted contribution of $-4.380$. [diagnostics.py](diagnostics.py) applies the two measurements to the same functions.

### 2. Give the interaction two shapes

At release $w_s=i d$ with $d=g''+\alpha g^3$. The cubic source starts at $g^3$ with derivative $i g^2d$. Read the field in the space spanned by $g,d$ and multiply by $h=g^2$ to obtain the emission space. [shapes.py](shapes.py) orthonormalises the inputs with weight $h$ to form $Q$, then sets $B=hQ$.

[moving.py](moving.py) can propagate the whole field with this fixed pair. [memory.py](memory.py) instead evaluates the kernel $K(\tau)=B^\dagger G(\tau)B$ analytically for the Gaussian on the line and integrates the emission history in time. Comparing these implementations tests the solver. Comparing either with NLS tests the model. The two errors are printed side by side.

### 3. Let the probe move

The dilating probe follows the core scale $\ell$. The chirped probe also carries the phase $b y^2$. Its initial rate $\beta=b'(0)$ follows from the probe condition. In the moving coordinate $z=y/\ell$, the second input becomes $d_\beta=d-\beta z^2g$. Remove the component along $g$ and compare with the residual from step 1.

### 4. Change one choice at a time

Run `python demo.py table`. The rows of Table 4 change the probe. The columns change the second input. Every forecast follows its own field. Neither the width nor the chirp is borrowed from NLS. The two error columns are percentages. The last column gives the limit of $E(s)/s^2$ as a fraction, computed before any time stepping by Eq. (61).

For the Gaussian, moving from A to either single change increases the error. Changing both gives 0.77%. For the hyperbolic secant, find the first time when the original pair takes the lead with the chirped probe. Which observation time would have led you to a different conclusion?

### 5. Try an intermediate direction

Run `python demo.py theta`. Keep the chirped probe and change only the second input before weighted orthonormalisation,

$$
d_\theta=d-\theta\beta z^2g.
$$

The endpoints $\theta=0,1$ correspond to the original and new pairs in the chirped row of Table 4. The middle value is an extra trial. Pick any value in $[0,1]$ with `--theta`. The terminal prints two groups of three error measures.

| Measured on | First contribution | Second contribution | Total |
| --- | --- | --- | --- |
| The same NLS wave | `D`, source outside the emission space | `coeff`, coefficient error within that space | `total`, instantaneous source error |
| The free forecast against NLS | `modulus`, amplitude error | `phase`, amplitude-weighted phase disagreement | `E`, complex-field error |

Within each group, the first two contributions add in quadrature. The source audit uses the true cubic source norm as denominator. Field errors use the initial field norm. The phase contribution follows from the pointwise identity

$$
|w_m-w|^2=(|w_m|-|w|)^2+2\bigl(|w_m||w|-\mathrm{Re}(\overline w w_m)\bigr).
$$

No phase alignment is applied. For the Gaussian, going from zero to half correction lowers the final source distance from 21.79% to 10.82%, yet the field error rises from 11.13% to 12.03%. What would a detector sensitive only to the modulus report? A measurement at the final instant leaves the earlier emission history undetermined.

### 6. Spend the second column differently

Edit just `my_direction` at the top of [demo.py](demo.py) and run `python demo.py custom`. Start with `return g**3`, then try `return z**2*g`. Supply a real, smooth, even function that decays on the reference grid. The first input remains $g$.

For a hyperbolic secant $d=g+(\alpha-2)g^3$. When does replacing $d$ by $g^3$ leave the span unchanged? Try the same argument for the Gaussian. The default control in [shapes.py](shapes.py) remains available for comparison.

## Resolution and checks

| Run | Interval | Points | Time step | Last time |
| --- | --- | ---: | ---: | ---: |
| Release and fixed field | $[-32,32)$ | 2048 | 0.0005 | 0.6 |
| Fixed Gaussian history | Real line | None | 0.00025 | 0.6 |
| Moving models and θ trial | $[-64,64)$ | 2048 | 0.0025 | 3 |

For a finer comparison, replace `grid = Grid()` in [demo.py](demo.py) with `grid = Grid(L=128, n=8192, ds=0.00125, stop=3, stride=20)`. This keeps the output spacing at 0.025. When changing the parameters, check the boundary tails, resolution and conditioning of the probe. The solver stops if it loses the local overlap root.

Run `python checks.py` to compare all sixteen percentages in Table 4 with their printed values, check mass drift and compare the fixed Gaussian solvers at 121 times. Two special cases test the zero initial chirp rate and the rank-one source of the exact sech soliton.

The example covers selected NLS calculations. Appendices C–E give the manuscript resolutions and further checks. The full research archive, independent moving-kernel solver and internal-wave solvers are outside this example.

## Credit and reuse

Please cite Longyuan Zhang, *Before You Evolve an Ansatz*, when referring to the tutorial. The [MIT License](LICENSE) covers this example directory. The manuscripts and supplements retain their [copyright terms](../../README.md#copyright-and-citation).
