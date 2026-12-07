"""The single source for the ProtogaLattice errata.

Edit this file, then run `python3 paper/checks/build_errata.py`. That script regenerates
`paper/errata.md`, `paper/ProtogaLattice-corrected.md` and `paper/ProtogaLattice-corrected.patch`
from this file and the pinned original. Do not edit those three files by hand.
"""

from dataclasses import dataclass
from typing import Tuple

ORIGINAL = "docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md"
ORIGINAL_SHA256 = "9e0fde93ce41c112f34a288fff85c89f51dfdd07209c06dfafb0991d350693e0"


@dataclass(frozen=True)
class Edit:
    find: str
    replace: str
    count: int = 1


@dataclass(frozen=True)
class Erratum:
    id: str
    title: str
    copy: str
    confidence: str
    lines: str
    summary: str
    evidence: str
    detail: str
    edits: Tuple[Edit, ...] = ()


ERRATA = (
    Erratum(
        id="ERR-PGL-001",
        title="orientation of Definition 9",
        copy="fixed",
        confidence="Confirmed",
        lines="461–467, 477–491, 662, 1116, 1134, 1162, 1184",
        summary="Definition 9's generators have the wrong orientation for Lemma 4's variables. Theorem 1 is false for `k ≥ 2` with the printed ideal.",
        evidence="Lean `literal_theorem1_false`, `interpolationDefect_mem`, `theorem1Corrected`, `Literal.vanishingIdeal_eq_map_rev`",
        detail="""\
Lemma 4 (lines 424–436) sets `Y_j = ∏_{ℓ=j+1}^{k} X_ℓ`, so `Y_j = X_{j+1} Y_{j+1}`. On 0/1 points this gives `Y_j Y_{j+1} = Y_j`, that is `Y_j (Y_{j+1} − 1) = 0`, and the interpolation points are the non-decreasing 0/1 vectors. Definition 9 (lines 461–467) uses `Z_{j+1,j} = Y_{j+1}(Y_j − 1)`, whose zeros are the non-increasing vectors. At `k = 2`, `(Y_0, Y_1) = (1, 0)` is a zero of every printed generator, and there `(L_0, L_1, L_2) = (1, −1, 1)`. With `f(w) = w²` and `(w_0, w_1, w_2) = (0, 1, 0)` the Theorem 1 polynomial is `2` at that point, so it is not in the printed ideal. The point `(1, 0)` also satisfies Theorem 1's "invertible or zero" hypothesis.

The paper mixes both orientations, which points to a slip rather than a design choice:

* Definition 9, Proposition 1 (lines 477–489), the `Y_max` remark (line 491), Claim 1's ideal `I'` (line 1116), Claim 3 (line 1134), Appendix D.3, and the index sets of Figures 2 and 3 use the printed orientation. Proposition 1 is correct for the printed ideal (`Literal.span_zPoly_le`).
* In D.3 (p. 37), the S-polynomial paragraph names `Z_ij` and `Z_rs` but binds `t` instead of `s` and permits index `k` in a ring with variables through `Y_{k−1}`. The corrected copy also fixes those indices.
* Claim 1's point set (line 1110) and its step `Y_{k−1}(1 − Y_k) = 0`, Claim 2 (line 1126), and D.4's equations (10) and (11) use the corrected one.

Fix: the generators are `Z_jj` and `Z_{j,j+1}`. The basis is `{Z_ij : i ≤ j}` (`span_zPoly_le`), monomials reduce to `Y_min` of their support (`mk_monomial_one`), and Theorem 1 holds over every commutative ring with no invertibility hypothesis (`interpolationDefect_mem`). The printed ideal is kept in Lean as `Literal.vanishingIdeal`, which `Literal.vanishingIdeal_eq_map_rev` shows is the corrected ideal under `Y_i ↦ Y_{k−1−i}`.""",
        edits=(
            Edit(r"$$\mathcal{I} = \langle Z_{0,0}, \dots, Z_{k-1,k-1}, Z_{1,0}, \dots, Z_{k-1,k-2} \rangle$$",
                 r"$$\mathcal{I} = \langle Z_{0,0}, \dots, Z_{k-1,k-1}, Z_{0,1}, \dots, Z_{k-2,k-1} \rangle$$"
                 "\n\n"
                 r"**[ERR-PGL-001]** *The printed generators $Z_{1,0}, \dots, Z_{k-1,k-2}$ have the opposite orientation to Lemma 4's variables.*"),
            Edit(r"Let  $\mathcal{G} := \{Z_{i,j}, 0 \leq j \leq i \leq k-1\}$  and*",
                 r"Let  $\mathcal{G} := \{Z_{i,j}, 0 \leq i \leq j \leq k-1\}$  and* **[ERR-PGL-001]**"),
            Edit(r"\\ j \leq i}}", r"\\ i \leq j}}", count=2),
            Edit(r"Q_{ij} Z_{ij} + R.$$", r"Q_{ij} Z_{ij} + R.$$" "\n\n" r"**[ERR-PGL-001]**"),
            Edit(r"since the relations  $Y_{i+1}Y_i = Y_{i+1}$  give  $Y_i Y_j = Y_i$  for every  $j \leq i$  by induction. Hence, every  $Z_{ij}$  with  $j \leq i$  lies in  $\mathcal{I}$ .",
                 r"since the relations  $Y_i Y_{i+1} = Y_i$  give  $Y_i Y_j = Y_i$  for every  $j \geq i$  by induction. Hence, every  $Z_{ij}$  with  $i \leq j$  lies in  $\mathcal{I}$ . **[ERR-PGL-001]**"),
            Edit(r"contains  $Z_{ij}$  for all  $j \leq i$ , thus any product of two variables  $Y_i Y_j$  is reduced to its variable of highest index  $Y_{\max\{i,j\}}$ .",
                 r"contains  $Z_{ij}$  for all  $i \leq j$ , thus any product of two variables  $Y_i Y_j$  is reduced to its variable of lowest index  $Y_{\min\{i,j\}}$ ."),
            Edit(r"is simply  $Y_{\max\{i \text{ st } \alpha_i \neq 0\}}$ .",
                 r"is simply  $Y_{\min\{i \text{ st } \alpha_i \neq 0\}}$ . **[ERR-PGL-001]**"),
            Edit(r"Compute  $(K_{rs})_{0 \leq s \leq r \leq k'-1}$  such that:",
                 r"Compute  $(K_{rs})_{0 \leq r \leq s \leq k'-1}$  such that: **[ERR-PGL-001]**"),
            Edit(r"Let  $\mathcal{I}' := \langle (Z_{j+1,j})_{j \in [0, k]} \rangle + \langle (Z_{jj})_{j \in [0, k]} \rangle$ .",
                 r"Let  $\mathcal{I}' := \langle (Z_{j,j+1})_{j \in [0, k-1]} \rangle + \langle (Z_{jj})_{j \in [0, k]} \rangle$ . **[ERR-PGL-001]**"),
            Edit(r"Next, because  $Z_{j+1,j} = 0$ , we have  $Y_{j+1} = Y_j Y_{j+1}$ , thus by induction we obtain  $U = Y_{i_{\max}}$  with  $i_{\max} = \max\{i, a_i \neq 0\}$",
                 r"Next, because  $Z_{j,j+1} = 0$ , we have  $Y_j = Y_j Y_{j+1}$ , thus by induction we obtain  $U = Y_{i_{\min}}$  with  $i_{\min} = \min\{i, a_i \neq 0\}$"),
            Edit(r"thus the dimension of  $\mathcal{M}/\mathcal{I}$  is  $k + 1$ .",
                 r"thus the dimension of  $\mathcal{M}/\mathcal{I}$  is  $k + 1$ . **[ERR-PGL-001]**"),
            Edit(r"with  $i, j, r, t \in [0, k], i \geq j$  and  $r \geq t$ .",
                 r"with  $i, j, r, s \in [0, k-1], i \leq j$  and  $r \leq s$ . **[ERR-PGL-001]**"),
            Edit(r"Notice that since  $i \geq j$  and  $r \geq i$ , we have  $r \geq j$  thus  $Z_{rj} \in \mathcal{G}$ .",
                 r"Notice that since  $i \leq j$  and  $r \leq i$ , we have  $r \leq j$  thus  $Z_{rj} \in \mathcal{G}$ . **[ERR-PGL-001]**"),
        ),
    ),
    Erratum(
        id="ERR-PGL-002",
        title="Figure 2 drops the quotient terms involving `Y_0`",
        copy="fixed",
        confidence="Confirmed",
        lines="547–551, 565, 601, 1230–1240",
        summary="Figure 2 drops the quotient terms that involve `Y_0`. As printed it is neither complete nor sound.",
        evidence="Lean `literal_fig2_not_complete`, `literal_fig2_not_complete_deg`, `literal_fig2_not_sound`, `literal_fig2_not_complete_bool`, `corrected_fig2_complete_bool`, `foldComplete`, `fold_complete`, `corrected_fig2_not_sound_bool`, `quotientCounts`, `basisMinimal`; `errata_examples.py`",
        detail="""\
Figure 2 has `k + 1` challenge variables `Y_0, …, Y_k`, coefficients `L_0 = Y_0` and `L_j = Y_j − Y_{j−1}`, a ghost zero witness with `L_{k+1} = 1 − Y_k` (Definition 10, footnote 8), and `y_0 ← 1` (line 587). The prover's quotients range over `1 ≤ s ≤ r ≤ k` (line 549), and Table 4 counts `k(k+1)/2` of them.

That index set is Definition 9's basis in `Y_0, …, Y_k` without the elements `Z_{r0} = Y_r(Y_0 − 1)`, which vanish at `y_0 = 1`. So Figure 2 inherits ERR-PGL-001.

* Not complete. At `k = 1` the only generator is `Z_11 = Y_1(Y_1 − 1)`, which vanishes at `y = (1, 0)`, where `w*(y) = w_0 − w_1`. Completeness would need `f(w_0 − w_1) = f(w_0)`. With `f(w) = w² + 3w`, `w_0 = 4`, `w_1 = −3`: `f(7) − f(4) = 42 ≠ 0` (`literal_fig2_not_complete`). The same holds with the degree check and nonzero challenges only (`literal_fig2_not_complete_deg`). The honest inputs `w_0 = 2`, `w_1 = 1` for `f(w) = w² − w` fail at the same point (`literal_fig2_not_complete_bool`).
* Not sound. The adversary chooses the accumulator. With `f(w) = w² − w`, `w_0 = 0` and `w_1 = −1` (all ternary, `f(w_1) = 2`), `f(w*(1, y)) − F(α) = y(y − 1) = Z_11(1, y)`, so `K_11 = 1` passes at every challenge (`literal_fig2_not_sound`, `errata_examples.py`).

Fix in the copy: in the corrected orientation the basis is `{Z_rs : 0 ≤ r ≤ s ≤ k}`, and `Z_{0s} = Y_0(Y_s − 1)` becomes `y_s − 1` at `y_0 = 1`, so those terms are kept. With them the honest inputs `w_0 = 2`, `w_1 = 1` pass with `K_11 = 1` and `K_01 = 2` (`corrected_fig2_complete_bool`). Lean proves the corrected Figure 2 complete in general (`foldComplete`, `fold_complete`). From an accumulator in `Ξ^acc_{γ,1}` and fresh inputs in `Ξ^fold_{B,1}`, with `deg f_i ≤ d` and `f(0) = 0`, the honest prover passes the degree check, and its output lies in `Ξ^acc_{γ',1}` with Theorem 2's `γ' = γ + (2kT + 1)B`. Figure 2's identity is also written as `H(Y) = Y_0 F(α) + …`, since as a polynomial identity in all variables it fails at `Y = 0`. D.4's equations (10) and (11) and lines 1239–1240 get the same index set. This restores completeness only; see ERR-PGL-003 and `corrected_fig2_not_sound_bool`.

Figure 3 (p. 22) also sends a quotient for each pair `0 ≤ s ≤ r ≤ k'−1`, giving `k'(k'+1)/2` indexed quotients. Table 4's Boot message formula counts `k'(k'−1)/2`. In the printed orientation the `k'` terms with `s = 0` vanish at both verifier evaluations because `y_0 = D_0 = 1`. Omitting them accounts for the difference, but Figure 3 lists them in the prover's message. After the orientation correction, `Z_{0s}(1,Y) = Y_s − 1` for `s > 0`, so the same omission requires a different justification.

The count gives an independent check. On the slice `y_0 = 1` the quotient part ranges over the polynomials of degree at most `d` that vanish at `(1, …, 1)` (`sliceDecomposition`), and no encoding of that space uses fewer than `binom(k + d, d) − 1` ring elements over a finite ring (`basisMinimal`). Table 4's `k(k+1)/2 · binom(k + d − 2, k)` is below that at `d = 2` for every `k` (1, 3, 6 against 2, 5, 9 for `k = 1, 2, 3`) and at `(k, d) = (1, 5)` (4 against 5), while the corrected index set gives exactly `binom(k + d, d) − 1` at `d = 2` (`quotientCounts`). The step from "the slice can be any element of that space" to "the honest prover needs all of it" is proved for PGL-Boot (`exists_sliceOne_bootDefect_eq`) and inferred for PGL-Fold.""",
        edits=(
            Edit(r"Compute  $(K_{rs})_{1 \leqslant s \leqslant r \leqslant k}$  such that:",
                 r"Compute  $(K_{rs})_{0 \leqslant r \leqslant s \leqslant k}$  such that: **[ERR-PGL-002]**"),
            Edit(r"$H(\mathcal{Y}) = F(\alpha) + \sum_{\substack{r,s \in [k] \\ s \leqslant r}}",
                 r"$H(\mathcal{Y}) = Y_0 F(\alpha) + \sum_{0 \leqslant r \leqslant s \leqslant k}"),
            Edit(r"\sum_{\substack{r,s \in [k] \\ s \leqslant r}}", r"\sum_{0 \leqslant r \leqslant s \leqslant k}", count=2),
            Edit(r"K_{rs}(\mathbf{y}) Z_{rs}(\mathbf{y}) + F(\alpha)$",
                 r"K_{rs}(\mathbf{y}) Z_{rs}(\mathbf{y}) + F(\alpha)$ **[ERR-PGL-002]**"),
            Edit(r"\\ &\quad + F(\alpha) \end{aligned}$",
                 r"\\ &\quad + F(\alpha) \end{aligned}$ **[ERR-PGL-002]**"),
            Edit(r"1 \leqslant r \leqslant s \leqslant k", r"0 \leqslant r \leqslant s \leqslant k", count=4),
            Edit(r"\tag{11}$$",
                 r"\tag{11}$$"
                 "\n\n"
                 r"**[ERR-PGL-002]** *The quotient terms with $r = 0$ are kept. At $y_0 = 1$ they equal $Q_{0s}(\mathbf{y})(y_s - 1)$, which is not zero.*"),
        ),
    ),
    Erratum(
        id="ERR-PGL-003",
        title="Cyclo's trick breaks soundness of PGL-Fold (fix proposed in DR-001, not agreed with the authors)",
        copy="marked",
        confidence="Confirmed",
        lines="495–511, 527, 587, 1243–1383",
        summary="With `y_0 ← 1` (Cyclo's trick) and the corrected index set, fresh witnesses with `f(w_j) ≠ 0` pass. Theorem 2's soundness fails for PGL-Fold.",
        evidence="Lean `foldCheat_accepts`, `foldCheatAccepts`, `fig2CheatIdentity`, `sliceDecomposition`, `theorem2Soundness_false`, `theorem2SoundnessHomogeneous_false`, `corrected_fig2_not_sound_bool`, `corrected_fig2_not_sound`; `errata_examples.py`",
        detail="""\
With the index set of ERR-PGL-002 and `y_0 = 1`, `Z_{0s}(1, y) = y_s − 1`, so `L_1(1, Y) = Z_{01}(1, Y)` and every `L_j(1, Y)` is a combination of the specialised generators. Every polynomial of degree at most `d ≥ 2` that vanishes at `(1, …, 1)` decomposes with `deg K_rs ≤ d − 2`, and every such sum has degree at most `d` and vanishes there (`sliceDecomposition`). And `f(w*(1, y)) − F(α)` vanishes at `(1, …, 1)` for every input, because `w*(1, …, 1) = w_0`. So the verifier's equation says nothing about the fresh witnesses.

Instance: `f(w) = w² − w`, `w_0 = 2`, fresh `w_1 = −1` with `f(w_1) = 2`. Then `f(w*(1, y)) − F(α) = (y − 1)(y − 4) = Z_11 − 4·Z_01`, constant quotients of degree `0 ≤ d − 2`. Lean refutes the knowledge-soundness direction of Theorem 2 itself, over Definition 6's relations and for every choice of `B_ext` and `ϱ` (`theorem2Soundness_false`). The model is `ZMod 11` with the centred norm, `C = {−1, 0, 1}`, `T = 1`, `A = I` and `B = 1`. There the cheat passes at every challenge, yet no opening of `t_1` satisfies `f` and `A` has no nonzero kernel vector. The statement is the deterministic form (the verifier accepts at every challenge), and the instance is minimal: `q = 11`, `|C| = 3`, `n = 1`, `k = 1`, `A = I`. In `ZMod 11` every element has centred norm at most `5 = γ'`, so the output norm bound holds automatically there. The attack does not rely on that, because what it bypasses is the check of `f`. Lean also checks the algebraic step on this instance (`corrected_fig2_not_sound_bool`) and with `w² + 3w` (`corrected_fig2_not_sound`).

Reading "homogenous" strictly (ERR-PGL-008) does not help. Lean refutes Theorem 2 again on the same model with `f(w) = w²`, homogeneous of degree `d = 2`: the accumulator `w_0 = 2` with `e = 4`, the fresh `w_1 = 1` with `f(w_1) = 1`, and `f(w*(1, y)) − F(α) = (y − 1)(y + 3) = Z_11 + 3·Z_01` (`theorem2SoundnessHomogeneous_false`). Homogeneity matters only for the repair. For homogeneous `f` the coefficient of `c_j^d` in `Φ*(w_0 + Σ c_j w_j)` is `Φ*(w_j)` without an extra variable, so DR-001's `u` can be dropped, but not its message change.

Why the trick works in Cyclo and not here. Cyclo folds only linear claims. Its range test and sum-check first reduce each fresh input to linear claims, and the fold then outputs `v + Σ_j s_j v'_j` (Cyclo, Figure 3, step 6). Its extractor rewinds one `s_j` at a time and subtracts transcripts (Cyclo, Lemma 4 and Theorem 3 (a)), and linear claims survive subtraction. So fixing the accumulator's coefficient to 1 loses nothing there. PGL-Fold checks `f` inside the fold. With `y_0 = 1` the check sees only the slice `Y_0 = 1`, which contains the accumulator's point `(1, …, 1)` and none of the fresh witnesses' points, all of which have `Y_0 = 0`.

We read this as an attack, not only a gap in the proof. `t_1 = A w_1` binds `w_1` under MSIS, so an extractor can only output `w_1` itself or a binding collision, and `w_1` violates `f`. Lean checks this step on the toy above only. The toy needs an injective `A`: Theorem 2's conclusion offers "or an MSIS solution exists" as an alternative, and for a compressing `A` (`κ < m`, as in every row of Table 3) a short nonzero kernel vector always exists, so that disjunct holds whatever the prover does and the statement as written cannot be refuted there. The extraction statements this project proves therefore name the binding break as a vector computed from the transcripts (`hfold_extract`, `boot_extract`). Where D.4 breaks: the extractor rewinds only `y_1, …, y_k` (line 1259), so Schwartz–Zippel gives `Ψ(1, Y_1, …, Y_k) = 0`, not `Ψ = 0`, and Proposition 1's uniqueness does not apply on that slice.

Lean proves that the check accepts such cheats for every `f`, `n`, `k` and input, over every commutative ring. For constraints of degree at most `d`, every `β*` and every `ω_0, …, ω_k`, some quotients with `deg K_rs ≤ d − 2` make the verifier's equation hold at every `y` with `y_0 = 1` (`fig2CheatIdentity`). So the prover that sends the honest `F`, these quotients and the honest `w*` with slack 1 meets the constraint equation of `Ξ^acc` at every challenge, for every input whose accumulator is valid, whatever the fresh witnesses are (`foldCheat_accepts`, `foldCheatAccepts`). Its output witness is the honest fold, so the opening and norm clauses follow from `mulVec_sum_smul` and `vecNorm_fig2Comb_le_acc`. Lean checks all clauses of `Ξ^acc` together on the toy above only. The copy marks Figure 2, Theorem 2 and D.4. Corollary 1 (lines 366–378) and the accumulator reconstruction of Section 4.2 (lines 354–362) depend on the same step. PGL-Boot's algebraic argument is not affected once ERR-PGL-001 and ERR-PGL-004 are fixed, because its `D` lies on the `y_0 = 1` slice and its soundness only needs `Φ(Σ b^j w̄_j) = e`. Lean proves that deterministic step (`bootSound`) and the extraction with explicit norm bounds (`boot_extract`, ERR-PGL-013).

No fix is agreed with the authors. Our candidate repair (a Protostar-style slack variable) is a decision of this project and is recorded separately, not in the corrected copy. It is DR-001 (`paper/decisions/DR-001-homogenized-fold.md`), and Lean proves its completeness (`hfoldComplete`, `hfold_complete`) the deterministic algebraic core of its soundness (`hfoldSound`, `hfold_sound`), and the rewinding extraction with explicit bounds (`hfold_extract`).""",
        edits=(
            Edit("see Section [A.2](#) for details.",
                 "see Section [A.2](#) for details.\n\n"
                 r"> **[ERR-PGL-003] Confirmed defect, no fix agreed with the authors.** With $y_0 \leftarrow 1$ "
                 r"(Cyclo's trick) and the index set of ERR-PGL-002, the generators $Z_{0s}$ become $y_s - 1$, so the "
                 r"verifier's equation also holds for fresh witnesses with $f(\mathbf{w}_j) \neq \mathbf{0}$. As printed "
                 r"(before ERR-PGL-002) the protocol is neither complete nor sound. Theorem 2's knowledge soundness does not "
                 r"hold for this protocol. This project proposes a fix, a Protostar-style slack variable (DR-001), "
                 r"which the authors have not confirmed. See `errata.md`."),
            Edit("### 5.3 A Witness Bootstrapping Protocol",
                 r"> **[ERR-PGL-003]** The knowledge-soundness direction of Theorem 2 does not hold for Figure 2 with "
                 r"$y_0 \leftarrow 1$; see the note under Figure 2. **[ERR-PGL-009]** The MSIS bound stated here "
                 r"differs from the one the proof in Appendix D.4 uses ($2\varrho B_{\text{ext}}$) and from Table 4; each is at least what the binding step needs."
                 "\n\n### 5.3 A Witness Bootstrapping Protocol"),
            Edit("***Soundness.***",
                 "***Soundness.***\n\n"
                 r"> **[ERR-PGL-003]** With $y_0 \leftarrow 1$ the extractor rewinds only $y_1, \dots, y_k$, so "
                 r"Schwartz–Zippel gives $\Psi(1, Y_1, \dots, Y_k) = 0$ rather than $\Psi = 0$. On that slice "
                 r"$L_1(1, \mathcal{Y}) = Z_{01}(1, \mathcal{Y})$, so Proposition 1's uniqueness no longer separates "
                 r"$\Phi^*(\overline{\boldsymbol{\omega}}_j)$ from the quotient part, and the conclusion "
                 r"$\Phi^*(\overline{\boldsymbol{\omega}}_j) = 0$ below does not follow. See `errata.md`."),
        ),
    ),
    Erratum(
        id="ERR-PGL-004",
        title="sign of PGL-Boot's `D` check",
        copy="fixed",
        confidence="Confirmed",
        lines="615, 672–673, 1433",
        summary="Sign error in PGL-Boot's `D` check: it must read `Σ b^j e_j = e − Σ Z_rs(D) K_rs(D)`.",
        evidence="Lean `literal_boot_dCheck_false`, `bootDCheck`, `bootDCheckCorrected`, `bootComplete`, `bootSound`; `errata_examples.py`",
        detail="""\
The prover computes `K_rs` with `H(Y) = Σ L_j(Y) e_j + Σ Z_rs(Y) K_rs(Y)` (line 664), and `H(D) = Φ(Σ b^j ω_j) = e`. So an honest prover satisfies `Σ b^j e_j = e − Σ Z_rs(D) K_rs(D)`. Figure 3 (lines 672–673), equation (3) (line 615) and D.5 (line 1433) print `+`. D.5's own correctness argument and its deduction `e = Σ L_j(D) e_j + P(D)` use `−`. Instance: `f(w) = w²`, `b = 5`, `w = 7 = 2 + 5·1`: `e = 49`, `Σ b^j e_j = 9`, `P(D) = 40`, and `9 ≠ 49 + 40` (`literal_boot_dCheck_false`, over `ℤ`).

Lean proves the corrected check over every commutative ring, for every base `b` and polynomial map `f`. `L_j(D) = b^j` (`eval_bootPoint_lagrange`), and every decomposition `H = Σ L_j e_j + P` gives `Σ b^j e_j = e − P(D)` (`bootDCheck`). With `f(0) = 0`, the honest `P` is Theorem 1's defect with the ghost zero witness, so it lies in the corrected ideal (`bootH_eq`, `bootDefect_mem`). The target `bootDCheckCorrected` states this with Mathlib notions only. With this sign and ERR-PGL-001's index set, Lean proves Figure 3 complete, including the degree check `deg K_rs ≤ d − 2` (`bootComplete`), and proves the deterministic core of its soundness (`bootSound`).""",
        edits=(
            Edit(r"$$\sum_{j=1}^{k'} b^{j-1} e_j = e + Z(D)K(D), \quad (3)$$",
                 r"$$\sum_{j=1}^{k'} b^{j-1} e_j = e - Z(D)K(D), \quad (3)$$" "\n\n" r"**[ERR-PGL-004]**"),
            Edit(r" $+ \sum_{r,s} Z_{rs}(D) K_{rs}(D)$", r" $- \sum_{r,s} Z_{rs}(D) K_{rs}(D)$ **[ERR-PGL-004]**"),
            Edit(r"We deduce from the check  $\sum_{j=0}^{k'-1} b^j e_j \stackrel{?}{=} e + \sum_{r,s} Z_{rs}(D) K_{rs}(D)$  that",
                 r"We deduce from the check  $\sum_{j=0}^{k'-1} b^j e_j \stackrel{?}{=} e - \sum_{r,s} Z_{rs}(D) K_{rs}(D)$  that **[ERR-PGL-004]**"),
        ),
    ),
    Erratum(
        id="ERR-PGL-005",
        title="`B_C` in Table 3",
        copy="fixed",
        confidence="Confirmed",
        lines="749, 759–763",
        summary="Table 3 lists `B_C = 16`; Section 6.1 gives `B_C = 2^{λ/N} − 1 = 15`, consistent with `C = {−7, …, 8}^32` and `T = 480`.",
        evidence="Lean `table3Challenges`; `errata_examples.py`",
        detail="""\
Section 6.1 (line 763) defines `B_C := 2^{λ/N} − 1`, which is 15 for `λ = 128` and `N = 32`. That gives `C = [−⌈B_C/2⌉ + 1, ⌈B_C/2⌉]^N = {−7, …, 8}^32`, `|C| = 2^128`, and `T = N·B_C = 480`, which is Table 3's `T`. Table 3's `B_C = 16` counts the coefficient values. A challenge has ℓ1 norm at most 256 and a difference at most 480, so `T` is a valid but loose bound, and the `2T` used for differences in D.4 is loose by a factor of 2. Lean checks these values, `|C| = 2^128`, and that both ℓ1 bounds are attained (`table3Challenges`).""",
        edits=(
            Edit("| $B_{\\mathcal{C}}$ | Range of challenge coefficients                         | 16                    |",
                 "| $B_{\\mathcal{C}}$ | Range of challenge coefficients                         | 15 **[ERR-PGL-005]**  |"),
        ),
    ),
    Erratum(
        id="ERR-PGL-006",
        title="degree and probability in D.4",
        copy="fixed",
        confidence="Confirmed",
        lines="1376",
        summary="\"(α, β)\" should be \"(α, δ)\"; the degree is `2^t − 1` per variable, not `2 log n` in total; the probability must read `1 − …`.",
        evidence="Lean `seedCoefficients` (D.4's step with these per-variable degrees), `natDegree_pow_seedFactor_le_self`, `eq_zero_of_pow_seed_tree`; derivation below",
        detail="""\
`β* = β + αδ` with `δ_l = δ^{2^{l−1}}` (line 541), so `pow_i(β*)` has degree up to `t` in `α` and up to `2^t − 1` in `δ`. Lemma 1 with two variables then gives probability at least `1 − 2(2^t − 1)/|C|`. With `n = 2^{24.4}` and `|C| = 2^{128}` this is still negligible. The printed text says "total degree `2 log n`", samples "`(α, β)`", and states the probability as `2 log n/|C|` without the `1 −`.

The degree in `δ` is in fact at most `n − 1` for `n` rows: row `i`'s weight `pow_i(β + αδ⃗)` has degree `i` in `δ` (`natDegree_pow_seedFactor_le_self`), and `n` values of `δ` suffice to separate the rows (`eq_zero_of_pow_seed_tree`). Since `n ≤ 2^t`, this sharpens the corrected bound. The copy keeps `2^t − 1`, which is valid.""",
        edits=(
            Edit(r"of total degree  $2 \log n$  that vanish on the random points  $(\alpha, \beta)$  drawn from  $\mathcal{C}^2$ , where we recall  $\mathcal{C}$  is a strong sampling set. It follows that with probability at least  $\frac{2 \log n}{|\mathcal{C}|}$ , these polynomials are 0",
                 r"of degree at most  $2^t - 1$  in each variable that vanish on the random points  $(\alpha, \delta)$  drawn from  $\mathcal{C}^2$ , where we recall  $\mathcal{C}$  is a strong sampling set. It follows that with probability at least  $1 - \frac{2(2^t - 1)}{|\mathcal{C}|}$ , these polynomials are 0 **[ERR-PGL-006]**"),
        ),
    ),
    Erratum(
        id="ERR-PGL-007",
        title="digit index in D.5",
        copy="fixed",
        confidence="Confirmed by reading",
        lines="1411",
        summary="D.5 sums `b^{j−1} w̄_j` over `j ∈ [0, k'−1]`; it must be `b^j`.",
        evidence="Lines 1399, 1415 use `b^j`",
        detail="""\
Line 1411 sums `b^{j−1} w̄_j` over `j ∈ [0, k'−1]`. Figure 3, Theorem 3 (line 719) and the surrounding lines (1399, 1415) use `b^j` with `j ∈ [0, k'−1]`. Section 5.3's univariate sketch (lines 609–632) uses the 1-indexed `b^{j−1}` consistently and is left as is.""",
        edits=(
            Edit(r"\|s_0 \sum_{j=0}^{k'-1} b^{j-1} \bar{\mathbf{w}}_j\|", r"\|s_0 \sum_{j=0}^{k'-1} b^{j} \bar{\mathbf{w}}_j\|"),
            Edit(r"&\leqslant \gamma_{\text{ext}}. \end{aligned}$$",
                 r"&\leqslant \gamma_{\text{ext}}. \end{aligned}$$" "\n\n" r"**[ERR-PGL-007]**"),
        ),
    ),
    Erratum(
        id="ERR-PGL-008",
        title="\"homogenous\"",
        copy="fixed",
        confidence="Confirmed by reading",
        lines="501",
        summary="`f(0) = 0` is called \"homogenous\". It means \"no constant term\"; the distinction matters for any repair of ERR-PGL-003.",
        evidence="Wording",
        detail="""\
Line 501 calls `f` "homogenous, i.e. `f(0) = 0`". Homogeneous means every monomial has the same degree. The paper only needs, and only states, that `f` has no constant term. The copy says "has no constant term". Reading it strictly does not repair Figure 2 (ERR-PGL-003, `theorem2SoundnessHomogeneous_false`).""",
        edits=(
            Edit(r"the constraints polynomial  $f$  is homogenous, i.e.  $f(\mathbf{0}) = 0$ .",
                 r"the constraints polynomial  $f$  has no constant term, i.e.  $f(\mathbf{0}) = 0$ . **[ERR-PGL-008]**"),
        ),
    ),
    Erratum(
        id="ERR-PGL-009",
        title="MSIS bound of PGL-Fold (open)",
        copy="marked",
        confidence="Confirmed",
        lines="509, 772, 1333",
        summary="The MSIS bound for PGL-Fold has three printed forms. Table 5 fits the proof's form, and Lean shows the binding step needs less than every printed form.",
        evidence="`table5_fit.py`; Lean `fold_msis_bounds`, `FoldMSISBounds`, `RelaxedOpeningCollision`",
        detail="""\
Theorem 2 (line 509) states `MSIS_{κ', m, 2(2T)^{2k}(2γ' + B)}`. The proof concludes under `MSIS_{κ, m, 2ϱB_ext}` with `ϱ = (2T)^k` and `B_ext = (2T)^k (k² + k + 1) γ'` (lines 1266, 1333). Table 4 (line 772) gives `(2T)^{2k}(k² + k + 1)(γ + (2kT + 1)B)`, half of the proof's bound. Theorem 2 also writes `κ'` where D.4 uses `κ`.

`table5_fit.py` compares Table 5's `log₂ B_MSIS` with each form, assuming `γ' = 64(2kT + 1)B`, `T = 480`, `B = 1` and an ℓ2 bound of `√(mN)` times the ℓ∞ bound, with `m = 2^{24.4}` at 0.108 GiB. The proof's form fits all twelve rows to within 0.2 bits. Theorem 2's stated form misses by 0.8, 2.0 and 2.9 bits for `k = 1, 2, 3`. That gap grows with `k`, so no constant conversion factor explains it, and Table 5 was not computed from Theorem 2's statement. Table 4's form misses by a constant 1 bit, a factor of 2 that the assumed conversion constant cannot separate from the proof's form. For the commitment half, Lean proves that the binding step needs only MSIS with `2(k + 1)(2T)^k γ'`, which is at most each of the three printed forms whenever `T ≥ 1` and `k ≥ 1` (`fold_msis_bounds`). D.4's route through the uniqueness of relaxed openings needs `2ϱB_ext` (`RelaxedOpeningCollision`), and Theorem 2's and Table 4's forms fall below it, but the direct consistency argument does not need it. So Theorem 2's statement is enough for binding, and the proof's `2ϱB_ext` overshoots by about `2^10.5`, `2^21.0` and `2^31.4` for `k = 1, 2, 3` at `T = 480`, exactly the ratios `1440`, `2150400` and `2875392000` (`MSISBitSizes`). The constraint half of Theorem 2 is false regardless (ERR-PGL-003). The copy marks it next to Theorem 2, inside the ERR-PGL-003 note.""",
    ),
    Erratum(
        id="ERR-PGL-010",
        title="per-digit claim in D.5",
        copy="none",
        confidence="Confirmed",
        lines="1429",
        summary="D.5 claims `Φ(w̄_j) = e_j` for every digit. Only `Φ(Σ b^j w̄_j) = e` follows, and that is all the proof needs.",
        evidence="Lean `literal_boot_per_digit_false`, `bootSound`",
        detail="""\
Line 1429 concludes `Φ(w̄_j) = e_j` for every `j`. A cheating prover can choose `e_1, …, e_{k'−1}` freely as long as the `D` check holds; only `Φ(Σ b^j w̄_j) = e` follows (`bootSound`), which is what the theorem needs. The cause is the same as in ERR-PGL-003. The extractor rewinds only `y_1, …, y_{k'−1}`, and at `y_0 = 1` each `L_j` with `j ≥ 1` is a combination of the `Z_{0s}(1, Y) = Y_s − 1`. So an error `δ_j = Φ(w̄_j) − e_j` moves into the quotients. At `D` the moved terms add `Σ_j b^j δ_j` to `Σ Z_rs(D) K_rs(D)`, and `Σ_j b^j e_j` drops by the same amount, so the `D` check still holds.

Instance, over every nontrivial commutative ring (`literal_boot_per_digit_false`): `k' = 2`, `f(w) = w²`, `b = 5`, honest digits `(2, 1)` of `w = 7`, `e = 49`, and `(e_0, e_1) = (4, 0)`, so `e_1 ≠ f(ω_1) = 1`. The constant quotients `K_00 = 1`, `K_01 = 3`, `K_11 = 1` pass the degree check and the corrected `D` check `4 = 49 − 45`. At every challenge `e*(1, y) = (y + 1)² = f(w*(1, y))`.""",
    ),
    Erratum(
        id="ERR-PGL-011",
        title="decomposition base of PGL-Boot",
        copy="fixed",
        confidence="Confirmed",
        lines="607, 719, 1387",
        summary="`k'` signed digits of norm at most `b − 1` reach only `b^{k'} − 1`, so decomposing every witness of norm `γ'` needs `b^{k'} ≥ γ' + 1`. Theorem 3's `b = ⌈(γ' − 1)^{1/k'}⌉` is too small.",
        evidence="Lean `literal_boot_base_false`, `literal_boot_digits_607_false`, `literal_boot_digits_1387_false`, `signedDigitsIff`, `correctedBootBase`",
        detail="""\
PGL-Boot splits a witness of norm at most `γ'` into `k'` digits with `‖w_j‖ ≤ b − 1` (D.5, line 1387). The coefficients of `R_q` are centred, so a coefficient `w` with `|w| ≤ γ'` needs signed digits `d_j ∈ [−(b − 1), b − 1]` with `w = Σ_j b^j d_j`. Such sums reach at most `(b − 1)(1 + b + … + b^{k'−1}) = b^{k'} − 1`, and they reach every integer up to that bound. So every such `w` has a decomposition if and only if `b^{k'} ≥ γ' + 1` (`signedDigitsIff`).

The paper states weaker conditions. Theorem 3 (line 719) sets `b = ⌈(γ' − 1)^{1/k'}⌉`, which only gives `b^{k'} ≥ γ' − 1`, the condition Section 5.3 gives for the decomposition (line 607). D.5 (line 1387) writes "Since `b^{k'} ≥ γ'`", which that `b` does not give and which is still one short. Instances over `ℤ`: with `γ' = 10` and `k' = 2`, Theorem 3 gives `b = ⌈√9⌉ = 3`, and two digits reach at most `2 + 3·2 = 8 < 10` (`literal_boot_base_false`, `literal_boot_digits_607_false`). With `γ' = 9 = 3²`, the value `9` is not reached either (`literal_boot_digits_1387_false`). For `q > γ' + b^{k'}` a representation modulo `q` with digits this small is one over `ℤ`, so the decomposition also fails in `R_q`.

Fix in the copy: `b = ⌈(γ' + 1)^{1/k'}⌉` in Theorem 3, and `b^{k'} ≥ γ' + 1` at lines 607 and 1387. With that `b` every such `w` has its digits (`correctedBootBase`). Theorem 3's output bound `γ = (2T(k' − 1) + 1)b` then uses the new `b`. Given the digits, Lean proves completeness with D.5's smaller bound `(2T(k' − 1) + 1)(b − 1)` (`bootComplete`).""",
        edits=(
            Edit(r"where  $b^{k'} \geq \gamma' - 1$ .",
                 r"where  $b^{k'} \geq \gamma' + 1$ . **[ERR-PGL-011]**"),
            Edit(r"$b = \lceil (\gamma' - 1)^{1/k'} \rceil$",
                 r"$b = \lceil (\gamma' + 1)^{1/k'} \rceil$ **[ERR-PGL-011]**"),
            Edit(r"Since  $b^{k'} \geqslant \gamma'$ ,",
                 r"Since  $b^{k'} \geqslant \gamma' + 1$ **[ERR-PGL-011]**,"),
        ),
    ),
    Erratum(
        id="ERR-PGL-012",
        title="Definition 6 admits the slack `s = 0`",
        copy="fixed",
        confidence="Confirmed",
        lines="308, 320, 326–328, 354–378",
        summary="Definition 6 allows the slack `s = 0`. Then `‖s w‖ ≤ B` holds for every `w`, so the norm clause of `Ξ^fold` and `Ξ^acc` bounds nothing. The slack should be a unit of `R_q`.",
        evidence="Lean `foldRel_zero_slack`, `accRel_zero_slack`, `zeroSlackAdmitted`, `zero_slack_unbounded`, `unit_slack_bounded`",
        detail="""\
Definition 6 (lines 326–328) asks for a slack `s ∈ R_q` with `‖s‖_op ≤ ϱ` and `‖s w‖ ≤ B`. Nothing excludes `s = 0`. Then `‖s w‖ = 0 ≤ B` for every `w`, and equation (1) gives `‖0‖_op = 0 ≤ ϱ`. So every opening of `t` that satisfies `f` lies in `Ξ^fold_{B,ϱ}` with slack 0, for every `B` and every `ϱ`, whatever its norm. The same holds for `Ξ^acc` and the accumulator equation (`foldRel_zero_slack`, `accRel_zero_slack`, `zeroSlackAdmitted`). Lean's norm model has no law for `‖0‖_op`, so these theorems assume `‖0‖_op ≤ ϱ`.

Instance: `ℤ` with the absolute value as both norms, `A = I` and `f(w) = w_0 w_1`, a degree-2 map with `f(0) = 0`. For every `B`, `Ξ^fold_{B,1}` and `Ξ^acc_{B,1}` contain the witness `((B + 1, 0), 0)`, whose opening has norm `B + 1` (`zero_slack_unbounded`). In the same model a unit slack does bound the opening, since `‖w‖ = ‖s w‖ ≤ B` (`unit_slack_bounded`).

The paper relies on the norm clause. Section 4.1 (line 308) says the extractor outputs a small factor `s` of bounded operator norm with `‖s w‖ ≤ B`. Section 4.2 (line 320) asks the extractor of the folding range proof (Definition 7) to recover a tight `w` from such a relaxed opening, and Corollary 1 (lines 366–378) uses it to remove the slack. A relaxed opening with `s = 0` gives that step no norm information. The proofs never need `s = 0`. Completeness uses `s = 1`, and D.4's extractor (lines 1260–1263) outputs products of differences of distinct challenges, which are units because `C` is a strong sampling set.

Fix in the copy: `s ∈ R_q^×`, a unit of `R_q`. The completeness relations with slack 1 and D.4's extracted witnesses satisfy it. The Lean relations `FoldRel` and `AccRel` keep the printed reading. The refutation of Theorem 2's soundness carries over to the fixed reading by inspection, without a separate Lean proof: its given witnesses all have slack 1, and no opening of `t_1` satisfies `f` whatever the slack (`toy_acc_valid`, `toy_no_opening`).""",
        edits=(
            Edit(r"s \in \mathcal{R}_q,", r"s \in \mathcal{R}_q^{\times},", count=2),
            Edit(r"f_i(\mathbf{x}_{\text{RP}}, \mathbf{w}) = e \end{array} \right\}.$$",
                 r"f_i(\mathbf{x}_{\text{RP}}, \mathbf{w}) = e \end{array} \right\}.$$"
                 "\n\n"
                 r"**[ERR-PGL-012]** *The slack $s$ must be a unit of $\mathcal{R}_q$. As printed, $s = 0$ is "
                 r"allowed, and then $\|s\mathbf{w}\| \leq B$ holds for every $\mathbf{w}$.*"),
        ),
    ),
    Erratum(
        id="ERR-PGL-013",
        title="D.5's extraction chain and Theorem 3's bounds",
        copy="marked",
        confidence="Confirmed",
        lines="719–725, 1395–1411",
        summary="D.5's chain at line 1411 has a false step and mixes the output bounds `γ` and `2γ'`. Theorem 3's `γ_ext` and slack hold in a proved range but are loose.",
        evidence="Lean `D5ChainStepFails`, `boot_extract`, `bootExtract_le_theorem3`, `BootExtraction`, `BootExtractionVsTheorem3`",
        detail="""\
Line 1411's step from the third to the fourth line amounts to `2T·Σ_{j=1}^{k'−1} b^j + 1 ≤ k'γ`. It fails at `k' = 3`, `T = 480`, `b = 6`, `γ' = 150`, where `γ = 11,526` and the proposed inequality reads `40,321 ≤ 34,578`. Before cancelling the positive factor `276,480,000`, it reads `11,147,950,080,000 ≤ 9,560,125,440,000` (`D5ChainStepFails`). Line 1397 instantiates D.4 with the output bound `γ`, while lines 1403 and 1407 bound the digits with `2γ'`, which is how Theorem 3's `γ_ext` becomes a product of `γ` and `γ'`. Theorem 3 also states the slack `(2T)^{k'}`, while line 1397 gives `(2T)^{k'−1}`.

Page 44 also writes `s_0 w̄_j` in the case `j = 0`, where the digit is `w̄_0`. For positive `j`, substituting `k = k' − 1` in D.4's page 41 bound gives the coefficient `(k' − j)(2T)^{k'−j−1}` on twice the output norm. D.5 uses `(2T)^{k'−j}` and changes the output norm. At a common output norm the latter coefficient dominates the former when `k' − j ≤ 2T`. Separately, D.4 defines `s_0 = s_1` and `s_j = ∏_{i=j}^{k'−1} z_i`, so `s_0/s_j` has only `j − 1` factors. Page 44's `(2T)^j` is a loose upper bound. The numerical refutation above concerns the subsequent inequality.

Table 4 (p. 24) lists a Boot MSIS bound of `(2T)^{2k'}((k')² + k' + 1)(γ + (2k'T + 1)b)`. Theorem 3 gives `2(k' − 1)(2T)^{2k'}γ(2γ')`. D.5 gives `2ϱ B_ext`, with `ϱ = (2T)^{k'−1}` and `B_ext = (2T)^{k'−1}((k'−1)² + k')γ`. These are three distinct formulas for the Boot row.

Lean proves the extraction directly by Abel summation (`boot_extract`, target `BootExtraction`). With `γ` the output bound and `D_l = Σ_{j≤l} b^j`, it gives slack `(2T)^{k'−1}`, `γ_ext = (2T)^{k'−1}γ + ((k'−1)T + Σ_{l=1}^{k'−1} D_l)(2T)^{k'−2}(2γ)`, and MSIS bound `2k'(2T)^{k'−1}γ`. Theorem 3's stated values are at least these whenever `T ≥ 1`, `γ' ≥ 1`, `k' ≥ 2` and `Σ_{j<k'} b^j ≤ 2T²γ'` (`bootExtract_le_theorem3`, target `BootExtractionVsTheorem3`), which covers `T = 480`. So Theorem 3 holds in that range, with loose bounds: at `T = 480`, `k' = 2`, `γ' = 2^20` the extracted `γ_ext` is about `2^31.9` against `2^60.7` (computed, not in Lean).""",
        edits=(
            Edit(r"where  $\gamma_{\text{ext}} := (k' - 1)\gamma(2T)^{k'}(2\gamma')$ .",
                 r"where  $\gamma_{\text{ext}} := (k' - 1)\gamma(2T)^{k'}(2\gamma')$ ."
                 "\n\n"
                 r"> **[ERR-PGL-013]** The chain in Appendix D.5 that derives these bounds has a false step (line 1411) and mixes the output bounds $\gamma$ and $2\gamma'$. The stated $\gamma_{\text{ext}}$ and slack still hold when $\sum_{j<k'} b^j \leq 2T^2\gamma'$, but the extraction gives much smaller values. See `errata.md`."),
        ),
    ),
    Erratum(
        id="ERR-PGL-014",
        title="degree of the range proof's constraint",
        copy="none",
        confidence="Inferred",
        lines="1054, 765–805",
        summary="With the Neo embedding the range proof's constraint has degree `log m + 1` in `(x_RP, w)`, so PGL-Fold's degree is `max(deg f, log m + 1)`, while Tables 4 and 5 use `deg f`.",
        evidence="Lean `totalDegree_ncFRP_le`, `stepNC`, `StepNC`; `paper/decisions/DR-003-range-proof-embedding.md`, `paper/decisions/DR-006-range-proof-ttrp.md`, `range_options.py`",
        detail="""\
Under the Neo embedding (DR-003), the range proof's constraint is `f_RP = ŷ − Σ_j eq(r'_hi, j)·w_j`. It has degree one in `w` and degree `ℓ_hi = log m` in the public input `r'_hi`. Figure 2 folds `ω_j = (x_j^RP, w_j)` as a whole, and so does DR-001, so the fold's degree is `max(deg f, ℓ_hi + 1)`, which is 26 at Table 3. Tables 4 and 5 use `d = deg f`. Line 1054's "f_RP has degree one" counts `w` only. The CRT-slot option does not avoid this (DR-003). Lean proves the upper bound `deg f_RP ≤ ℓ_hi + 1` (`totalDegree_ncFRP_le`) and proves Corollary 1's step over this project's ring, the range proof on each fresh input and then DR-001's fold, complete and special-sound at any fold degree `d ≥ ℓ_hi + 1` (`stepNC`). That the degree is exactly `ℓ_hi + 1`, so that a smaller fold degree fails, is inferred, and only for this `x_RP`. Giving the fold the tensors of blocks of `r'_hi` instead lowers it to the number of blocks plus one, at the price of a larger `x_RP` (DR-006). A sum-check that moves both claims to a shared point removes it, as Cyclo does (DR-006). TTRP does not help: its output claim has the same shape (DR-006). At `k = 1` the degree costs about 24 extra ring elements per fold; at `k ≥ 2` it is impractical. This project's v1 removes it since DR-015 (2026-10-28): one sum-check runs the range proof, Π_CCS and the accumulator's claim, and the accumulator carries the sum-check's point instead of folding it, so the rows the fold folds have degree 1. Since DR-027 (2026-11-18) each instance's claims are stacked into one claim of 2 ring elements, so the fold has 2 rows and sends `t = 1` ring element (`V1LaneSizes`). The erratum stands for the paper as printed.""",
    ),
    Erratum(
        id="ERR-PGL-015",
        title="D.4 applies Lemma 1 to polynomials built from extracted witnesses",
        copy="none",
        confidence="Confirmed by reading",
        lines="923, 1255–1266, 1368–1383",
        summary="D.4's extractor holds `k + 1` transcripts that differ only in `y`, yet applies Lemma 1 in `(α, δ)` to polynomials built from the extracted openings. A binding argument repairs this without rewinding `α` and `δ`, as Cyclo's extractors do. A tree of transcripts, as AFK22 assumes, also does, but its cost at this project's v1 is about `2^127` prover calls, about all of Module-SIS's estimated security.",
        evidence="Lean `SeedTree`, `HFoldTreeSS`, `HFoldTreeExtraction`, `V1LaneStepTreeSS`, `V1LaneKnowledgeErrors`, `V1LaneBindKnowledge`, `V1LaneBindArithmetic`, `V1LaneBindShapes`; computed `paper/checks/v1_security.py`",
        detail="""\
Step 2 of D.4's extractor rewinds only `y_1, …, y_k` (lines 1255–1266), so its `k + 1` transcripts share `δ` and `α`. Lines 1368–1383 then apply Lemma 1 to `Ψ` and to the polynomials in `(α, δ)` whose coefficients come from the extracted openings. Those openings are computed from transcripts drawn after the challenges, so Lemma 1's premise, a polynomial fixed before sampling, does not hold as written. Two repairs are standard. The first shows that binding fixes the openings before `δ` and `α` are drawn, so neither is rewound. Cyclo's extractors argue this way: they rerun the prover with fresh challenges and compare openings, and unequal openings give a binding break (Cyclo, Theorem 1 and Theorem 3 (b)). The second extracts from a tree of transcripts that also branches on `δ` and `α`, which is the hypothesis of AFK22 (cited at line 923). Lean proves the second for DR-001's fold, PGL-Boot, Π_NC, and a whole step of this project's v1, DR-030's step on the lane cube. It is DR-015's one sum-check for Π_NC, Π_CCS and the accumulator's claims, then the `λ⃗` that stacks each instance's readings into one claim (DR-027), then DR-001's fold at degree 1 on the two stacked rows (`V1LaneStepTreeSS`). From every tree with `n` values of `δ`, `t + 1` values of `α` under each and `d + 1` values of `c` under each, with each node free to use its own challenges, extraction succeeds or returns an explicit binding break (`SeedTree`, `HFoldTreeSS`, `HFoldTreeExtraction`).

The tree branches `n` ways at `δ`, once per row. A circuit family with `n ≤ poly(λ)` meets line 923's polynomial arity condition for this challenge. That condition alone bounds neither the concrete product of the branching factors nor the dependence of the extracted openings on the challenges. At v1's parameters (DR-030's step on the lane cube at degree 7 and a key of `2^21` ring elements, whose fold has two rows, `|C| = 5^64`, DR-022, DR-026) the fold's own tree has 16 leaves, 2 values of `σ`, of `δ`, of `α_f` and of `c`, but the sum-check's has `2^33 · 3 · 9^27` and `λ⃗`'s three coordinates another `2^3`, so one step's tree has between `2^127` and `2^128` leaves while its knowledge error is between `253/2^128` and `255/2^128`, about `2^−120.01` (Lean `V1LaneKnowledgeErrors`). By AFK22's Proposition 2 the extractor's expected cost is about that many prover calls, so an asymptotic efficiency claim for this tree route also needs a polynomial bound on the full tree size in the chosen parameter family. At these sizes it loses about 127 bits, about all of Module-SIS's 127.20 bits in ADPS16's quantum model and well inside its 166.79 in the default model, both at the light chain's bound 16,777,216 on v1's key of `2^21` ring elements at κ = 17 (computed, `paper/checks/v1_security.py`, which asserts the tree's size against Lean's and these bits). At DR-027's stacked step on `2^20` rows, v1's step until DR-030, the tree had between `2^117` and `2^118` leaves. At DR-015's step, v1's until 2026-11-18, it had between `2^129` and `2^130`, and at DR-010's step, v1's until 2026-10-28, between `2^174` and `2^175`, more than Module-SIS's security. The binding route avoids the `σ`, `δ` and `α` branching: binding fixes the openings before those challenges, only `c` is rewound, and the rest are counting statements about fixed polynomials. Lean proves it for one step of v1 at `k = 1`, the front end on the lane cube then DR-001's fold at degree 1 on the two stacked rows. At v1's 254 units, within the budget of 255, the extractor makes fewer than 365 expected prover calls, 363.11 (computed), and its threshold is below `3/2^121`, about `2^−119.42`. ACK21's bound on the collision game's expected queries is proved too (`V1LaneBindKnowledge`, `V1LaneBindArithmetic`, `V1LaneBindShapes`, `CollisionGameQueries`; computed, the script asserts the threshold's bits and the calls). ERR-PGL-003 is a separate and stronger defect of the same proof.""",
    ),
    Erratum(
        id="ERR-PGL-016",
        title="Unbounded-depth composition has no argument, and extraction does not compose across PGL-Boot",
        copy="none",
        confidence="Confirmed",
        lines="20, 94, 106–107, 130, 142, 366–374, 509–521, 719–725",
        summary="The paper claims that PGL-Boot gives unbounded-depth folding for IVC but states no composition theorem. PGL-Boot returns its input only as a relaxed opening, while the fold's extraction needs slack 1, so slacks and MSIS bounds multiply at every boot.",
        evidence="Lean `RelHBootExtraction`, `ChainExtraction`, `ChainBoundClosed`, `V1ChainThreshold`, `V1ChainThresholdChosenGaps`, `RepairedChainBounded`, `V1RepairCost`",
        detail="""\
Lines 20, 94, 106–107, 142 and 515 and Table 2 (line 130) say that PGL-Boot makes folding composable to unbounded depth. No theorem or argument backs this. Knowledge soundness of a run is argued backwards from the final accumulator, so the relation each step's extractor returns must be the relation the previous step's extractor accepts. Theorem 2 (lines 509–511) and Corollary 1 (lines 366–374) extract from outputs with slack 1. Theorem 3 (lines 719–725) and Section 5.3 return PGL-Boot's input only in `Ξ^acc_{γ_ext,(2T)^{k'}}`, a relaxed opening whose slack is a product of challenge differences.

Lean measures the consequence. From relaxed outputs, PGL-Boot's input slack is the product of the slacks of the rewound branches (`RelHBootExtraction`). Over a schedule with `n_b` boots the slack bound is `Z^{(k+1)^{n_b} − 1}` and the norm bound grows by a factor `M = Z + 2(kT + Σ_l D_l)` per boot (`ChainExtraction`, `ChainBoundClosed`). With this project's parameters before DR-004 (`v1NoRepair`: `q = 2^64 − 2^32 + 1`, `T = 336`, `k' = 2`, `b = 703`, a boot after every 64 folds) the MSIS bound the extraction needs is about `2^30.37` with no boot, about `2^60.59` after one boot, and at least `q/2` from two boots on, so binding says nothing (`V1ChainThreshold`). Rewinding pairs chosen with gap 1 would keep the slack at 1, but the bound would still reach `q/2` from four boots on (`V1ChainThresholdChosenGaps`), because PGL-Boot bounds only the combination of its digits, not the digits themselves.

A repair is a decision of this project, recorded in `paper/decisions/DR-004-boot-composition.md`: run the folding range proof on sub-digits of PGL-Boot's digits and reconstruct the boot's input instead of extracting it, as Corollary 1 does for the accumulator. Lean proves that the slack then stays 1 and every MSIS bound is independent of the schedule's length (`RepairedChainBounded`). At the boot's profile (`Params.v1Boot`) it adds 152192 bytes per boot, 113216 of proof and 38976 of commitments, and the proof per 64-fold cycle grows by about 14.5%, from 936704 to 1072096 bytes, since the repair's selector also raises the fold's degree by one (`V1RepairedSizes`). This project's v1 has since dropped the boot (DR-002): an accumulator takes at most 64 folds from bound 0, and every MSIS bound of the extraction is then at most `2^24` (`V1LaneFoldChain`). The repair is deferred with the boot.""",
    ),
    Erratum(
        id="ERR-PGL-017",
        title="The comparison with sum-check schemes in the abstract and Table 2",
        copy="none",
        confidence="Inferred",
        lines="15, 22, 73, 130–132, 780–782",
        summary="With ERR-PGL-014 a fold as the paper specifies it sends about 15 KB at Table 5's size, not 8.13 KB, and it still runs one sum-check of `log₂(mN)` rounds, as many as SuperNeo's at the same witness size. The recursion saving is real, 4.4 to 7.7 times fewer hash permutations than SuperNeo per fold at this project's v1, but it comes from the bounded depth and the absence of a per-fold decomposition, not from fewer rounds or oracle requests.",
        evidence="`paper/checks/recursion_costs.py`, `paper/recursion-costs.md`, ERR-PGL-014, ERR-PGL-016, DR-006, DR-008",
        detail="""\
The abstract (lines 15 and 22) and line 73 attribute the large verifier circuits of sum-check schemes to their many random-oracle calls, and say that ProtogaLattice needs fewer calls, a smaller verifier circuit and a 4× shorter proof. Table 2 (lines 130–132) gives 6.52 KB and about 30 rounds for ProtogaLattice, against about 100 KB and more than 60 rounds for SuperNeo.

* **Proof size.** Table 4's formula at `d = deg f = 2` gives 26 ring elements of fold message, plus Appendix C's Π_NC: 8.39 KiB at Table 5's first row, against the printed 8.13 KB. With ERR-PGL-014 the fold has degree 26 at Table 3, so it sends `t + 25 = 50` ring elements. With DR-003's Neo embedding Π_NC ends with two ring elements, not one element of `E`. Together that is 15,232 bytes at Table 5's size, 1.77 times the formula (`recursion_costs.py`). This project's v1 sends 5,952 bytes per fold, Π_CCS's readings included, 0.69 times the formula (`recursion_costs.py`). Its step departs from the paper's Corollary 1. Since DR-015 its accumulator carries its point instead of folding it, so its fold has degree 1. Since DR-026 its CCS has degree 7, and since DR-030 the CCS's rows are the lanes of the witness's coefficients, so all 25 of its sum-check rounds send 8 elements of `E`. Since DR-027 each instance sends the 6 values of its readings in `E` and one stacked claim of 2 ring elements, where its claims took 10. Its ring element has 64 coefficients, the paper's 32. Cyclo reports 31.8 KB at a `2^27`-entry witness (Cyclo's Table 1), so v1's proof, at a witness of `2^25` coefficients, a quarter of that, is about 5.3 times smaller than Cyclo's (inferred, at 1,000 bytes per KB). That is v1's step, through DR-015's, DR-027's and DR-030's departures, not the fold the paper specifies.
* **Rounds.** Π_NC is a sum-check of `ℓ = log₂(mN)` rounds of degree 4, about 30 at Table 5, which matches Table 2's "~30". SuperNeo's Π_CCS is one sum-check of `log₂ m` rounds, also of degree 4 at `b = 2`, which batches the constraints, the norm checks and the evaluation claims (SuperNeo, Section 7.3). At the same witness size the two have the same number of rounds. This project's v1 runs 25, one sum-check that batches Π_NC, Π_CCS and the accumulator's claim, as SuperNeo's does. The algebraic fold removes the constraint terms from that sum-check, not the sum-check. Table 2's "> 60" does not follow from SuperNeo's protocol: the sum-check has 33 rounds at SuperNeo's Section 8.1 parameters (`m = 2^33`), or 27 when its padded field-vector length is `2^27`. Sections 7.4 and 7.5 then give a verifier challenge for the random linear combination and a prover message for decomposition. These are distinct from the sum-check rounds.
* **Oracle calls.** In a Poseidon2 duplex a squeeze of `n` elements costs at most `⌈n/12⌉` permutations, and absorbing costs one per 12 elements. Per fold v1 squeezes 140 field elements, 20 of them for its four challenges of `C` and 6 for DR-027's `λ⃗`, and SuperNeo 158 with packed challenges. Counted as squeezes the two are about equal. Counted as permutations the claim holds, but the difference comes from the data each scheme hashes.
* **Where the saving comes from.** In a recursive circuit (DR-008's model), a v1 fold takes 507 permutations and SuperNeo's 2,240 to 3,921, depending on where its IVC cuts the accumulator and on its number of digits (11 suffice at one fresh instance, Section 8.1 uses 13). SuperNeo's cost is its decomposition: every fold produces `k` digit claims with their own commitments and evaluations. v1 has one commitment and no decomposition, because it folds at most 64 times per accumulator. That is the bounded depth that Cyclo also has. The unbounded depth that would match SuperNeo relies on PGL-Boot, which has no composition argument (ERR-PGL-016).""",
    ),
    Erratum(
        id="ERR-PGL-018",
        title="The naive embedding of F_q constraints is complete but not sound",
        copy="none",
        confidence="Confirmed",
        lines="310–314",
        summary="Line 314 calls embedding each F_q element as one R_q element \"valid\". It is complete, but an R_q solution need not come from an F_q solution: at Table 3's `d' = 4` every `x² = c` has one in R_q. This project's ring `F_q[X]/(X^64 + 1)` shows it too: 2 is not a square in F_q, and `y = X^16 − X^48`, with coefficients in `[−1, 1]`, has `y² = 2`. Line 310's R1CS example also leaves out that a witness over F_q has no small norm.",
        evidence="`paper/checks/field_embedding.py`; `paper/decisions/DR-009-field-circuits-golden-vector.md`, `paper/decisions/DR-010-field-circuits-ccs-linearization.md`, `paper/decisions/DR-022-field-ring.md`",
        detail="""\
Line 310 expresses an R1CS over `F` by committing to its witness and taking `f_i(w) = a_i^T w · b_i^T w − c_i^T w` over `R_q`, and line 314 calls the embedding of each `F_q` element as one `R_q` element "valid but somewhat wasteful". Two things are left out. The relation needs `‖w‖ ≤ B`, while an embedded `F_q` value has norm up to `q/2`, so every value has to be split into digits first, 41 balanced-ternary digits at a 64-bit `q`. And a solution over `R_q` is not a solution over `F_q`. With `d' = 4`, `R_q` splits into four copies of `F_{q^8}` (Lemma 2), so a ring solution is only a tuple of solutions over `F_{q^8}`, where every element of `F_q` is a square: `x² = c` has a solution in `R_q` for every `c`, square in `F_q` or not. This project's ring shows the same. It is `F_q[X]/(X^64 + 1)` over `q = 2^64 − 59` (DR-022), the product of two copies of `F_{q^32}`, where every element of `F_q` is a square. Since `q ≡ 5 (mod 8)`, 2 is not a square in `F_q`, but `X^16` is a primitive 8th root of unity and `y = X^16 − X^48 = ζ_8 + ζ_8^{−1}` satisfies `y² = 2`. Its coefficients are in `[−1, 1]`, so the norm bound does not exclude it (`field_embedding.py`). A polynomial constraint over `R_q` that holds at every constant and at no other element vanishes at all `q` constants, so its degree is at least `q` (inferred). So the embedding proves only that a solution exists over the extension, which suffices for some statements, such as evaluating Poseidon2, and fails for others, such as one that some value is not a square.

The NTT-slot packing that line 314 calls compatible gives slots `F_{q^8}` at Table 3's `d' = 4`, not `F_q`. A prime with slots `F_q` splits `X^N + 1` completely, and then Lemma 2's invertibility of challenge differences fails. Cyclo's embedding, which line 314 also mentions, is sound: it commits to each value's digits as a polynomial, checks the constraints over `F_q` with a sum-check, and leaves only linear claims over `R_q` (Cyclo, Section 7). This project adopts it (DR-010).""",
    ),
)

REINTERPRETATIONS = """\
* **Theorem 1's hypothesis** that the `Y_j` and `1 − Y_j` are "invertible or zero" (line 469) is dropped in Lean. It only serves Claim 1's description of the variety; the proof needs Claims 2 and 3 alone, and the degree of `f` plays no role.
* **Appendix D.1** (Gröbner bases over rings) is not formalized. Proposition 1 is replaced by an explicit normal form (`nfCoeff`, `ofCoeff`), injectivity of evaluation at the `k + 1` points (`ofCoeff_eq_of_eval_pt`) and uniqueness of the remainder (`nf_unique`).
* **D.2 Claim 2** (line 1126) pairs `c_j` with `P_j`. Page 36 reverses both endpoint values for `c_k = 1 − Y_{k−1}`: it is 1 at the all-zero point `P_0` and 0 at every point with at least one trailing one. With the paper's `P_j`, `c_j = L_j` equals one at `P_{k−j}`. Lean indexes the points by the Lagrange polynomial they select: `pt k j` has `Y_i = 1` iff `j ≤ i`, and `eval_pt_lagrange` gives `L_i(pt k j) = δ_ij`.
* **D.2 Claim 3** (line 1128) states the isomorphism on `M` rather than `M/I`. Lean: `quotientEquivPi : MvPolynomial (Fin k) R ⧸ vanishingIdeal R k ≃+* (Fin (k + 1) → R)`.
* **Lemma 4** is proved for any commutative ring acting on any module (`acc_closed`, `acc_closed_Y`); `acc_eq_sum_lagrange` identifies its coefficients with Theorem 1's `L_j` under `Y_i ↦ ∏_{ℓ>i} X_ℓ`.
* **Figure 2's counterexamples** use one constraint row (`n = 1`, so `pow_1(β*) = 1` and `F(α) = e = f(w_0)`). A refutation of that special case refutes the general claim. The verifier (`foldVerifier`), the honest prover (`foldHonest`) and completeness (`foldComplete`) cover every `n`.
* **PGL-Fold's completeness** (`foldComplete`) holds for every `δ` and `α`, not only challenges, and needs no lower bound on `T`, because D.4 bounds `‖y_1 − 1‖_op` by `T + 1`. The honest quotients come from an explicit division of `H − Y_0 F(α)` (`divQuot`), not from Gröbner theory. Figure 2's check `H(t_i) = 1`, needed only for special-sound relations, is not modelled.
* **Lemma 1** (line 203) is proved with the probability written as the fraction of `C^k` on which `f` vanishes (`lemma1`, target `Lemma1`), for any commutative ring and a finite sampling set. The deterministic soundness statements do not use it yet; they use that a polynomial of degree at most `d` in each variable that vanishes on `S^n`, for a sampling set `S` with `|S| > d`, is zero over any commutative ring (`eq_zero_of_eval_grid`, target `gridVanishing`).
* **Figure 3** is modelled with `Φ = Σ_i pow_i(β) f_i` as one polynomial map, since `β` is fixed in PGL-Boot. `D_j = Σ_{i ≤ j} b^i` (line 634) is used in its sum form; the closed form `(b^{j+1} − 1)/(b − 1)` needs `b − 1` invertible. Theorem 3 (line 719) writes `D ∈ R_q^{k'−1}`, but Figure 3 has `k'` variables `Y_0, …, Y_{k'−1}`; Lean takes all `k'` coordinates, with `D_0 = 1`. The ERR-PGL-010 instance does not model commitments; its digits are the openings of the `t_j`.
* **PGL-Boot's verifier** (`bootChecks`, `bootVerifier`) takes the digits of `x^{RP}` as an input, with `Σ_j b^j x_j = x^{RP}` as a hypothesis, since Figure 3 has the verifier compute them. Completeness (`bootComplete`) assumes `T ≥ 1`: `y_0 = 1` is not a challenge, and D.5 bounds `‖y_1 − y_0‖_op` by `2T`. The honest quotients come from an explicit division of the defect `P` with `deg K_rs ≤ deg P − 2` (`divQuot`), not from Gröbner theory. Soundness (`bootSound`) is the deterministic core: one set of openings `w̄_j` and acceptance at every challenge tuple in `S^{k'−1}`. The extraction with norm bounds is `boot_extract` (ERR-PGL-013). Both hold for every `k' ≥ 1`, where Theorem 3 asks `k' ≥ 2`."""
