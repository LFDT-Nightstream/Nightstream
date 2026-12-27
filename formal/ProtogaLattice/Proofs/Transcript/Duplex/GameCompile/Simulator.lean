import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimScore

/-!
# The simulator of a compiled verifier, as one prover with coins

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`sim g cod tag verdict D B` maps a computation `B` that queries a permutation to one
state-restoration prover with coins of its own (`CoinRestorer`). It follows the prover
transformation of Chiesa and Orrù, ePrint 2025/536, Section 5.4 (D2SQuery), for the codec of
`Spec/Transcript/Duplex/GameCompile.lean`, and differs from it as listed under "Differences from
the paper" below.

* A query that the pairs so far answer is answered from them (`answerFrom`).
* A fresh inverse query, and a fresh forward query at no site, goes to the permutation.
* A fresh forward query at the block of a site is answered without the permutation. At the first
  answer of a draw the prover restores at the draw's node, receives the game's coin, and flips a
  uniform preimage of the coin under the codec's decoding (`fiberDraw`; the paper's item 4(e)
  and D2SAlgo item 3(e)). It gives the computation the next rate of that preimage and holds back
  the rest (`SimState.hid`, the paper's `Cache_p`). When the rate has room after a draw ends it
  restores at the draws that follow with no message between, at most `D` in all (`genChain`),
  fills what is left with uniform elements, and flips a uniform capacity.
* At the end it names a path on which the game's result is the computation's verdict, if the
  draws it answered hold one (`finalPos`), with the computation's result and the pairs.

The public part of the state after each answer is `simulate` of the sup-form theorem
(`Simulate.lean`), by definition.

`sim_asks`, `sim_atMost`: for a computation of at most `N` queries the prover asks at most `N`
queries and restores at most `D · N` times, on every path and for every coin.

`coinScore_eq_expect_fix`, `coinScore_le_of_forall`, `exists_fix_ge`: the score of a prover with
coins is the mean, over its tapes, of the scores of the provers with positions `X.fix ρ`; so a
bound for every prover with positions within the counts bounds it, and one tape does at least
as well. `sim_score_le_of_restorers`, `sim_score_le_jointValue`: the same for the simulator,
whose tapes each give a prover of at most `N` queries and `D · N` restorations.

Differences from the paper (ePrint 2025/536: Definition 3.12, Lemma 5.1, Section 5.4,
Theorem 6.1).

* The simulator keeps the permutation. The paper's D2SQuery samples its own answers to `p` and
  `p⁻¹` (items 3(b), 4(c)iii, 4(d)ii) and D2SAlgo queries only the protocol's random oracles.
  `sim` sends a fresh inverse query, and a fresh forward query at no site, to the permutation.
* The decoding is exactly regular (`Regular`). The paper's codec has a bias `ε_cdc`, with terms
  for it in Lemma 5.1; a decoding with a bias is not covered here.
* No salt. The paper's game and transformation carry salts; `Game` and `sim` have none.
* The count. The paper's prover makes one query of the protocol's oracles for each forward
  query of the permutation, `θ⋆ = t_p`, and none for an inverse query. `sim` is charged `D · N`
  restorations, `N` counting the forward and the inverse queries, and `D` the longest run of
  draws with no message between.
* Not a machine. The paper gives D2SQuery and BackTrack with running times. `sim` finds the
  site of a query and the position of a draw's node by choice (`simStep`, `fiberDraw`,
  `finalPos`) and samples a uniform preimage as a uniform element of the fiber's subtype. Only
  the counts of queries and restorations are proved; no running time is.

Scope. This module defines the prover, proves its counts and derandomises its score. It does
not bound the computation by the prover's score. That statement is `SimulatorBound`, a
proposition of the computation and the count that `simulatorBound`
(`Proofs.Transcript.Duplex.GameCompile.SimBound`) proves for a computation whose verdict is the
result of a play of the compiled verifier; `SimulatorBound.le_jointValue` shows that it gives
the bound by the supremum that `card_fails_le_jointValue` proves. The branches of the definition
that give an empty rate are for states that the invariant of `Simulate.lean` excludes; the
counts hold on them too.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α β F : Type}

section Def

variable [Zero F] [Fintype F] {r c : ℕ} {g : Game α} {T S Out : Type}

open Classical in
/-- A restoration at a node that is the draw `draw C bad next`, and a uniform preimage of the
game's coin under `dec`. `other` where no position has that node or the coin has no preimage. -/
noncomputable def fiberDraw (C : Type) [Fintype C] [Nonempty C] (bad : Finset C)
    (next : C → Game α) {len : ℕ} (dec : (Fin len → F) → C)
    (k : (Fin len → F) → CoinRestorer T S g Out) (other : CoinRestorer T S g Out) :
    CoinRestorer T S g Out :=
  if here : ∃ p : Pos g, Pos.node g p = draw C bad next then
    CoinRestorer.restoreAs here.choose _ here.choose_spec fun coin : C =>
      if ne : Nonempty {v : Fin len → F // dec v = coin} then
        haveI := ne
        .flip {v : Fin len → F // dec v = coin} fun v => k v.1
      else other
  else other

/-- The first answer of a draw: a restoration at its node and the elements of a preimage. -/
noncomputable def drawAt : (g' : Game α) → Codec F g' → (List F → CoinRestorer T S g Out) →
    CoinRestorer T S g Out → CoinRestorer T S g Out
  | draw C bad next, ⟨_, dec, _⟩, k, other =>
    fiberDraw C bad next dec.1 (fun v => k (List.ofFn v)) other
  | pure _, _, _, other => other
  | recv _ _, _, _, other => other

/-- **The rest of an answer's rate.** From a node, `m` elements of the rate, with at most `d`
restorations: a draw of at most `m` elements is restored and read whole and the next node gives
the rest; a longer draw is restored, gives `m` elements and holds back its other elements,
pending at the answer; a node that is no draw gives uniform elements. The continuation takes the
elements and, for the answer, what is held back. The cases follow `chain`. -/
noncomputable def genChain : (g' : Game α) → Codec F g' → ℕ → ℕ →
    (List F → (Block F r c → List (PendingDraw α F r c × List F)) → CoinRestorer T S g Out) →
    CoinRestorer T S g Out
  | draw C bad next, ⟨len, dec, cods⟩, d, m, k =>
    match d with
    | 0 => k [] fun _ => []
    | d + 1 =>
      if len ≤ m then
        fiberDraw C bad next dec.1
          (fun v => genChain (next (dec.1 v)) (cods (dec.1 v)) d (m - len)
            fun es held => k (List.ofFn v ++ es) held)
          (k [] fun _ => [])
      else if m = 0 then k [] fun _ => []
      else
        fiberDraw C bad next dec.1
          (fun v => k ((List.ofFn v).take m) fun key =>
            [(⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, (List.ofFn v).take m, len - m, key⟩,
              (List.ofFn v).drop m)])
          (k [] fun _ => [])
  | pure _, _, _, m, k => .flip (Fin m → F) fun v => k (List.ofFn v) fun _ => []
  | recv _ _, _, _, m, k => .flip (Fin m → F) fun v => k (List.ofFn v) fun _ => []

/-- **One answer for the pending draw `p`**, whose elements not yet given are `w`. If they fit
the rate, the answer gives them and then the rate of the draws that follow (`genChain`);
otherwise it gives the next `r` and holds back the others. The capacity is uniform. The cases
follow `advance`. -/
noncomputable def stage (d : ℕ) (p : PendingDraw α F r c) (w : List F)
    (hid : List (PendingDraw α F r c × List F))
    (k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out) :
    CoinRestorer T S g Out :=
  if p.rem ≤ r then
    genChain (childNode p.node.1 p.node.2 (p.got ++ w)).1
      (childNode p.node.1 p.node.2 (p.got ++ w)).2 d (r - p.rem) fun es held =>
        .flip (Fin c → F) fun cap =>
          k (vecOf r (w ++ es), cap) (held (vecOf r (w ++ es), cap) ++ hid)
  else
    .flip (Fin c → F) fun cap =>
      k (vecOf r (w.take r), cap)
        ((⟨p.node, p.got ++ List.ofFn (vecOf r (w.take r)), p.rem - r,
          (vecOf r (w.take r), cap)⟩, w.drop r) :: hid)

open Classical in
/-- **The answer at the block of a site**, with at most `D` restorations: the `first` answer of
a draw restores at its node; a later one takes the elements held back for it. -/
noncomputable def siteGen (D : ℕ) (p : PendingDraw α F r c) (first : Prop)
    (hid : List (PendingDraw α F r c × List F))
    (k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out)
    (other : CoinRestorer T S g Out) : CoinRestorer T S g Out :=
  if first then
    match D with
    | 0 => other
    | D + 1 => drawAt p.node.1 p.node.2 (fun w => stage D p w hid k) other
  else
    match takePending p hid with
    | some (w, rest) => stage D p w rest k
    | none => other

end Def

section Sim

variable [Add F] [Zero F] [Fintype F] [DecidableEq F] {r c : ℕ}

/-- The simulator's state: the pairs given to the computation, the public state of `simulate`,
and the elements held back for each pending draw. -/
structure SimState (α F : Type) (r c : ℕ) where
  /-- The pairs given to the computation, the newest first. -/
  h : List (Block F r c × Block F r c)
  /-- The draws logged and the pending draws, as `simulate` has them. -/
  x : Log α × List (PendingDraw α F r c)
  /-- The elements held back for each pending draw. -/
  hid : List (PendingDraw α F r c × List F)

/-- The simulator's state before any query. -/
def SimState.init : SimState α F r c := ⟨[], ([], []), []⟩

open Classical in
/-- A path on which the game's result is `res`, among the draws `log`, if one exists. -/
noncomputable def finalPos (g : Game α) (log : Log α) (res : Option α) : Pos g :=
  if path : ∃ p : Pos g, walk log g p = res then path.choose else Classical.arbitrary _

variable (g : Game α) (cod : Codec F g) (tag : Fin c → F) (D : ℕ)

open Classical in
/-- **One query of the computation.** -/
noncomputable def simStep {Out : Type} (s : SimState α F r c) (t : PermQuery (Block F r c))
    (next : Block F r c → SimState α F r c →
      CoinRestorer (PermQuery (Block F r c)) (Block F r c) g Out) :
    CoinRestorer (PermQuery (Block F r c)) (Block F r c) g Out :=
  if Known s.h t then next (answerFrom s.h t) ⟨reveal t (answerFrom s.h t) :: s.h, s.x, s.hid⟩
  else
    match t with
    | .inr z => .query (.inr z) fun u =>
        next u ⟨reveal (.inr z) u :: s.h, simulate g cod tag s.h s.x (.inr z) u, s.hid⟩
    | .inl y =>
      if found : ∃ w, SiteAt g cod tag s.h y w then
        siteGen D
          (sitePending found.choose.1 found.choose.2.2.1 found.choose.2.2.2.1
            found.choose.2.2.2.2 y)
          ((Duplex.rest found.choose.2.2.2.1).length + found.choose.2.2.2.2 * r = 0) s.hid
          (fun u hid => next u ⟨(y, u) :: s.h, simulate g cod tag s.h s.x (.inl y) u, hid⟩)
          (.query (.inl y) fun u =>
            next u ⟨(y, u) :: s.h, simulate g cod tag s.h s.x (.inl y) u, s.hid⟩)
      else
        .query (.inl y) fun u =>
          next u ⟨(y, u) :: s.h, simulate g cod tag s.h s.x (.inl y) u, s.hid⟩

/-- **The simulator**: the prover with coins of a computation `B` that queries a permutation,
from the state `s`. Its output is the computation's result with the pairs given to it. -/
noncomputable def simFrom (verdict : β → Option α) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) β → SimState α F r c →
      CoinRestorer (PermQuery (Block F r c)) (Block F r c) g
        (β × List (Block F r c × Block F r c))
  | .pure b, s => .name (finalPos g (elogOf s.x.1 s.hid) (verdict b)) (b, s.h)
  | .query t k, s => simStep g cod tag D s t fun u s' => simFrom verdict (k u) s'

/-- **The simulator of the computation `B`.** -/
noncomputable def sim (verdict : β → Option α)
    (B : OracleComp (PermQuery (Block F r c)) (Block F r c) β) :
    CoinRestorer (PermQuery (Block F r c)) (Block F r c) g
      (β × List (Block F r c × Block F r c)) :=
  simFrom g cod tag D verdict B SimState.init

end Sim

section Counts

variable [Zero F] [Fintype F] {r c : ℕ} {g : Game α} {T S Out : Type}

open Classical in
omit [Zero F] in
theorem fiberDraw_asks {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α}
    {len : ℕ} {dec : (Fin len → F) → C} {k : (Fin len → F) → CoinRestorer T S g Out}
    {other : CoinRestorer T S g Out} {n : ℕ} (each : ∀ v, (k v).Asks n) (rest : other.Asks n) :
    (fiberDraw C bad next dec k other).Asks n := by
  unfold fiberDraw
  split
  · refine CoinRestorer.asks_restoreAs _ _ _ fun coin => ?_
    split
    · exact .flip fun v => each v.1
    · exact rest
  · exact rest

open Classical in
omit [Zero F] in
theorem fiberDraw_atMost {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} {len : ℕ} {dec : (Fin len → F) → C}
    {k : (Fin len → F) → CoinRestorer T S g Out} {other : CoinRestorer T S g Out} {n : ℕ}
    (each : ∀ v, (k v).AtMost n) (rest : other.AtMost n) :
    (fiberDraw C bad next dec k other).AtMost (n + 1) := by
  unfold fiberDraw
  split
  · refine CoinRestorer.atMost_restoreAs _ _ _ fun coin => ?_
    split
    · exact .flip fun v => each v.1
    · exact rest
  · exact rest.mono (Nat.le_succ n)

theorem genChain_asks {n : ℕ} : ∀ (g' : Game α) (cod' : Codec F g') (d m : ℕ)
    (k : List F → (Block F r c → List (PendingDraw α F r c × List F)) →
      CoinRestorer T S g Out), (∀ es held, (k es held).Asks n) →
    (genChain g' cod' d m k).Asks n
  | draw C bad next, ⟨len, dec, cods⟩, 0, m, k, each => each _ _
  | draw C bad next, ⟨len, dec, cods⟩, d + 1, m, k, each => by
    simp only [genChain]
    split
    · exact fiberDraw_asks
        (fun v => genChain_asks _ _ d _ _ fun es held => each _ _) (each _ _)
    · split
      · exact each _ _
      · exact fiberDraw_asks (fun v => each _ _) (each _ _)
  | pure _, _, _, m, k, each => .flip fun v => each _ _
  | recv _ _, _, _, m, k, each => .flip fun v => each _ _

theorem genChain_atMost {n : ℕ} : ∀ (g' : Game α) (cod' : Codec F g') (d m : ℕ)
    (k : List F → (Block F r c → List (PendingDraw α F r c × List F)) →
      CoinRestorer T S g Out), (∀ es held, (k es held).AtMost n) →
    (genChain g' cod' d m k).AtMost (d + n)
  | draw C bad next, ⟨len, dec, cods⟩, 0, m, k, each => (each _ _).mono (by omega)
  | draw C bad next, ⟨len, dec, cods⟩, d + 1, m, k, each => by
    simp only [genChain]
    have step : d + 1 + n = d + n + 1 := by omega
    rw [step]
    split
    · exact fiberDraw_atMost
        (fun v => genChain_atMost _ _ d _ _ fun es held => each _ _)
        ((each _ _).mono (by omega))
    · split
      · exact (each _ _).mono (by omega)
      · exact fiberDraw_atMost (fun v => (each _ _).mono (by omega))
          ((each _ _).mono (by omega))
  | pure _, _, d, m, k, each => .flip fun v => (each _ _).mono (by omega)
  | recv _ _, _, d, m, k, each => .flip fun v => (each _ _).mono (by omega)

theorem stage_asks {d n : ℕ} {p : PendingDraw α F r c} {w : List F}
    {hid : List (PendingDraw α F r c × List F)}
    {k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out}
    (each : ∀ u held, (k u held).Asks n) : (stage d p w hid k).Asks n := by
  unfold stage
  split
  · exact genChain_asks _ _ _ _ _ fun es held => .flip fun cap => each _ _
  · exact .flip fun cap => each _ _

theorem stage_atMost {d n : ℕ} {p : PendingDraw α F r c} {w : List F}
    {hid : List (PendingDraw α F r c × List F)}
    {k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out}
    (each : ∀ u held, (k u held).AtMost n) : (stage d p w hid k).AtMost (d + n) := by
  unfold stage
  split
  · exact genChain_atMost _ _ _ _ _ fun es held => .flip fun cap => each _ _
  · exact .flip fun cap => (each _ _).mono (by omega)

omit [Zero F] in
theorem drawAt_asks {n : ℕ} : ∀ (g' : Game α) (cod' : Codec F g')
    {k : List F → CoinRestorer T S g Out} {other : CoinRestorer T S g Out},
    (∀ w, (k w).Asks n) → other.Asks n → (drawAt g' cod' k other).Asks n
  | draw _ _ _, ⟨_, _, _⟩, _, _, each, rest => fiberDraw_asks (fun _ => each _) rest
  | pure _, _, _, _, _, rest => rest
  | recv _ _, _, _, _, _, rest => rest

omit [Zero F] in
theorem drawAt_atMost {n : ℕ} : ∀ (g' : Game α) (cod' : Codec F g')
    {k : List F → CoinRestorer T S g Out} {other : CoinRestorer T S g Out},
    (∀ w, (k w).AtMost n) → other.AtMost n → (drawAt g' cod' k other).AtMost (n + 1)
  | draw _ _ _, ⟨_, _, _⟩, _, _, each, rest => fiberDraw_atMost (fun _ => each _) rest
  | pure _, _, _, _, _, rest => rest.mono (Nat.le_succ n)
  | recv _ _, _, _, _, _, rest => rest.mono (Nat.le_succ n)

theorem siteGen_asks {D n : ℕ} {p : PendingDraw α F r c} {first : Prop}
    {hid : List (PendingDraw α F r c × List F)}
    {k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out}
    {other : CoinRestorer T S g Out} (each : ∀ u held, (k u held).Asks n)
    (rest : other.Asks n) : (siteGen D p first hid k other).Asks n := by
  unfold siteGen
  split
  · cases D with
    | zero => exact rest
    | succ D => exact drawAt_asks _ _ (fun w => stage_asks each) rest
  · split
    · exact stage_asks each
    · exact rest

theorem siteGen_atMost {D n : ℕ} {p : PendingDraw α F r c} {first : Prop}
    {hid : List (PendingDraw α F r c × List F)}
    {k : Block F r c → List (PendingDraw α F r c × List F) → CoinRestorer T S g Out}
    {other : CoinRestorer T S g Out} (each : ∀ u held, (k u held).AtMost n)
    (rest : other.AtMost n) : (siteGen D p first hid k other).AtMost (D + n) := by
  unfold siteGen
  split
  · cases D with
    | zero => exact rest.mono (by omega)
    | succ D =>
        have step : D + 1 + n = D + n + 1 := by omega
        rw [step]
        exact drawAt_atMost _ _ (fun w => stage_atMost each) (rest.mono (by omega))
  · split
    · exact stage_atMost each
    · exact rest.mono (by omega)

end Counts

section SimCounts

variable [Add F] [Zero F] [Fintype F] [DecidableEq F] {r c : ℕ} (g : Game α) (cod : Codec F g)
  (tag : Fin c → F) (D : ℕ)

theorem simStep_asks {Out : Type} {n : ℕ} (s : SimState α F r c)
    (t : PermQuery (Block F r c))
    {next : Block F r c → SimState α F r c →
      CoinRestorer (PermQuery (Block F r c)) (Block F r c) g Out}
    (each : ∀ u s', (next u s').Asks n) : (simStep g cod tag D s t next).Asks (n + 1) := by
  unfold simStep
  split
  · exact (each _ _).mono (Nat.le_succ n)
  · split
    · exact .query fun u => each _ _
    · split
      · exact siteGen_asks (fun u held => (each _ _).mono (Nat.le_succ n))
          (.query fun u => each _ _)
      · exact .query fun u => each _ _

theorem simStep_atMost {Out : Type} {n : ℕ} (s : SimState α F r c)
    (t : PermQuery (Block F r c))
    {next : Block F r c → SimState α F r c →
      CoinRestorer (PermQuery (Block F r c)) (Block F r c) g Out}
    (each : ∀ u s', (next u s').AtMost n) : (simStep g cod tag D s t next).AtMost (D + n) := by
  unfold simStep
  split
  · exact (each _ _).mono (by omega)
  · split
    · exact .query fun u => (each _ _).mono (by omega)
    · split
      · exact siteGen_atMost (fun u held => each _ _) (.query fun u => each _ _)
      · exact .query fun u => (each _ _).mono (by omega)

/-- **The simulator asks no more than the computation.** -/
theorem simFrom_asks (verdict : β → Option α)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N) :
    ∀ s : SimState α F r c, (simFrom g cod tag D verdict B s).Asks N := by
  induction hB with
  | pure b Q => exact fun s => .name _ _ _
  | query h ih => exact fun s => simStep_asks g cod tag D s _ fun u s' => ih u s'

/-- **The simulator restores at most `D` times for each query of the computation.** -/
theorem simFrom_atMost (verdict : β → Option α)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N) :
    ∀ s : SimState α F r c, (simFrom g cod tag D verdict B s).AtMost (D * N) := by
  induction hB with
  | pure b Q => exact fun s => .name _ _ _
  | query h ih =>
      intro s
      rw [Nat.mul_succ, Nat.add_comm]
      exact simStep_atMost g cod tag D s _ fun u s' => ih u s'

theorem sim_asks (verdict : β → Option α)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N) :
    (sim g cod tag D verdict B).Asks N :=
  simFrom_asks g cod tag D verdict hB _

theorem sim_atMost (verdict : β → Option α)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N) :
    (sim g cod tag D verdict B).AtMost (D * N) :=
  simFrom_atMost g cod tag D verdict hB _

end SimCounts

section Mixture

variable {S Out : Type} [Fintype S] [DecidableEq S] {g : Game α}
  (E : List (S × S) → Out → Option α → Prop)

/-- **The score of a prover with coins is the mean of the scores of its tapes' provers.** -/
theorem coinScore_eq_expect_fix (hr : List (S × S)) (log : Log α)
    (X : CoinRestorer (PermQuery S) S g Out) :
    coinScore E hr log X = 𝔼 ρ : X.Coins, restorerScore E hr log (X.fix ρ) := by
  unfold coinScore restorerScore
  rw [Finset.expect_comm]
  exact expect_congr rfl fun σ _ => (CoinRestorer.expect_prob_fix _ X log _).symm

/-- **A bound for each tape's prover bounds the prover with coins.** -/
theorem coinScore_le_of_forall {hr : List (S × S)} {log : Log α}
    {X : CoinRestorer (PermQuery S) S g Out} {δ : ℝ}
    (each : ∀ ρ : X.Coins, restorerScore E hr log (X.fix ρ) ≤ δ) : coinScore E hr log X ≤ δ := by
  rw [coinScore_eq_expect_fix]
  exact (expect_le_expect fun ρ _ => each ρ).trans_eq (Fintype.expect_const δ)

/-- **One tape does at least as well as the prover with coins.** -/
theorem exists_fix_ge (hr : List (S × S)) (log : Log α)
    (X : CoinRestorer (PermQuery S) S g Out) :
    ∃ ρ : X.Coins, coinScore E hr log X ≤ restorerScore E hr log (X.fix ρ) := by
  obtain ⟨ρ, -, best⟩ := exists_max_image (univ : Finset X.Coins)
    (fun ρ => restorerScore E hr log (X.fix ρ)) univ_nonempty
  exact ⟨ρ, coinScore_le_of_forall E fun ρ' => best ρ' (mem_univ ρ')⟩

/-- **The prover with coins is within the value of the provers with positions.** -/
theorem coinScore_le_jointValue {nq nr : ℕ} (hr : List (S × S)) (log : Log α)
    {X : CoinRestorer (PermQuery S) S g Out} (atMost : X.AtMost nr) (asks : X.Asks nq) :
    coinScore E hr log X ≤ jointValue g E nq nr hr log :=
  coinScore_le_of_forall E fun ρ =>
    restorerScore_le_jointValue E hr log (CoinRestorer.atMost_fix atMost ρ)
      (CoinRestorer.asks_fix asks ρ)

end Mixture

section Bound

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} (g : Game α) (cod : Codec F g)
  (tag : Fin c → F) (roots : Finset (Fin c → F)) (D : ℕ) (verdict : β → Option α)
  (Fails : β → List (Block F r c × Block F r c) → Prop)

/-- **Every bound for the provers with positions holds of the simulator.** Let `δ` bound the
probability of `Simulated` for every prover with positions of at most `N` queries and `D · N`
restorations. Then `δ` bounds it for the simulator of a computation of at most `N` queries. -/
theorem sim_score_le_of_restorers
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N)
    {δ : ℝ}
    (each : ∀ X : Restorer (PermQuery (Block F r c)) (Block F r c) g
        (β × List (Block F r c × Block F r c)),
      X.AtMost (D * N) → X.Asks N →
        restorerScore (Simulated roots tag verdict Fails) [] [] X ≤ δ) :
    coinScore (Simulated roots tag verdict Fails) [] [] (sim g cod tag D verdict B) ≤ δ :=
  coinScore_le_of_forall _ fun ρ =>
    each _ (CoinRestorer.atMost_fix (sim_atMost g cod tag D verdict hB) ρ)
      (CoinRestorer.asks_fix (sim_asks g cod tag D verdict hB) ρ)

theorem sim_score_le_jointValue
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N) :
    coinScore (Simulated roots tag verdict Fails) [] [] (sim g cod tag D verdict B) ≤
      jointValue g (Simulated roots tag verdict Fails) N (D * N) [] [] :=
  coinScore_le_jointValue _ [] [] (sim_atMost g cod tag D verdict hB)
    (sim_asks g cod tag D verdict hB)

open Classical in
/-- **The bound by the simulator**, a proposition. For the computation `B` and the count `N`:
the share of the permutations on which `B` has a verdict and `Fails` holds of its result and the
pairs that its queries revealed is at most `permSlack` times the probability of `Simulated` for
the simulator of `B`, plus the capacity collisions of `N` queries. It is `card_fails_le_jointValue`
with the supremum replaced by the one prover `sim g cod tag D verdict B`. `simulatorBound`
(`Proofs.Transcript.Duplex.GameCompile.SimBound`) proves it under the hypotheses of
`card_fails_le_jointValue`. -/
def SimulatorBound (B : OracleComp (PermQuery (Block F r c)) (Block F r c) β) (N : ℕ) : Prop :=
  (#{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
        Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} : ℝ) /
      (Fintype.card (Block F r c)).factorial ≤
    permSlack (Fintype.card (Block F r c)) N *
        coinScore (Simulated roots tag verdict Fails) [] [] (sim g cod tag D verdict B) +
      ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ)

variable {g cod tag roots D verdict Fails}

open Classical in
/-- The bound by the simulator gives the bound by the supremum. -/
theorem SimulatorBound.le_jointValue
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ}
    (bound : SimulatorBound g cod tag roots D verdict Fails B N) (hB : B.QueryBound N) :
    (#{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
          Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) N *
          jointValue g (Simulated roots tag verdict Fails) N (D * N) [] [] +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ) :=
  bound.trans (add_le_add_left (mul_le_mul_of_nonneg_left
    (sim_score_le_jointValue g cod tag roots D verdict Fails hB) (permSlack_nonneg _ _)) _)

end Bound

end ProtogaLattice.Compression.Game
