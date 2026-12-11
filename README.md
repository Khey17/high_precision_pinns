# High Precision PINNs for Burgers Profiles

Reproduced four experiments from Wang et al. on the one dimensional Burgers equation and tested whether changing the network or the sampling rule improved the result. The PINN learns a rescaled velocity profile as the physical velocity gradient steepens. Burgers has an exact solution in this setting, so we can check the predicted profile as well as the equation residual.

[Original paper](https://arxiv.org/abs/2506.19243v1) · [Authors’ code](https://github.com/RoyWangyx/High%2Dprecision%2DPINNs%2Dunbounded%2Ddomains%2D)

![The exact Burgers velocity and the Fourier PINN prediction plotted in physical space and time, alongside their absolute difference](figures/burgers_test_velocity.png)

The first two panels show the exact velocity and the Fourier PINN prediction near the front. The third shows their absolute difference. Each time row uses the same profile test points mapped back to physical space.

[Move the time slider](https://khey17.github.io/high_precision_pinns/visualizations/burgers%2Dfront.html) · [Switch between physical and rescaled axes](https://khey17.github.io/high_precision_pinns/visualizations/burgers%2Dprofile%2Dcollapse.html)

## What we found

* **Burgers baselines.** Building in the known far field trend improved agreement with the exact profiles for both values of λ. The exact case at λ = 0.5 reached a training loss of 2.21 × 10<sup>−19</sup>. [Baseline plots](figures/burgers_reproduction.png)
* **Architecture and sampling.** Fourier features with uniform sampling gave the lowest RMS equation residual, about five times smaller than the plain MLP with uniform sampling. Chebyshev sampling helped the plain MLP and raised the residual for the Fourier MLP. [Training curves and residuals](figures/burgers_extensions.png)
* **2D Boussinesq.** We evaluated two checkpoints released by the paper’s authors on the same 5,000 points. The RMS residual over six equations fell from 6.43 × 10<sup>−3</sup> after Adam to 1.41 × 10<sup>−6</sup> at the final checkpoint. [Checkpoint plots](figures/boussinesq_checkpoints.png)

The Burgers comparison below fixes λ = 0.5 and uses the known far field trend. Each configuration ran for 20,000 optimizer updates with one seed and was evaluated on the same 4,096 points.

<table>
<thead>
<tr><th>Network</th><th>Sampling</th><th>RMS residual</th></tr>
</thead>
<tbody>
<tr><td>Plain MLP</td><td>Uniform</td><td>4.93 × 10<sup>−10</sup></td></tr>
<tr><td>Plain MLP</td><td>Chebyshev</td><td>2.08 × 10<sup>−10</sup></td></tr>
<tr><td>Fourier MLP</td><td>Uniform</td><td><strong>9.67 × 10<sup>−11</sup></strong></td></tr>
<tr><td>Fourier MLP</td><td>Chebyshev</td><td>1.70 × 10<sup>−10</sup></td></tr>
<tr><td>Spline KAN</td><td>Uniform</td><td>2.19 × 10<sup>−8</sup></td></tr>
</tbody>
</table>

The global relative L² profile error was about 1.09 × 10<sup>−9</sup> for all five runs. The residual measures agreement with the equation. The profile error measures agreement with the reference values. [Profile and error plots](figures/burgers_profile_evaluation.png)

## Repository

* [Source](src/high_precision_pinns) contains the Burgers equation, coordinate map, loss, models, and optimizer.
* [Configs](configs) and [tests](tests) cover the original setup and the extensions.
* [Figures](figures) and [demo source](visualizations) accompany the results.

## Run

Use Python 3.10 or newer in a virtual environment.

<pre><code>pip install .
hppinn train &#45;&#45;config configs/smoke.yaml</code></pre>

Use the [experiment configs](configs) for the full Burgers runs. After all eight runs finish, `python scripts/make_report_figures.py` rebuilds the Burgers plots. Run `python scripts/evaluate_boussinesq.py` to evaluate the two released 2D checkpoints.
