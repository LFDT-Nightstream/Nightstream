import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Bound
import ProtogaLattice.Proofs.Security.Oracle.Traced

/-!
# One adversary for the first failing certificate: no factor in the number of certificates

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "The union over certificates
costs bits". Paper: ePrint 2023/1646, Theorem 1, whose error has no factor in the number of
vertices: one adversary outputs the first vertex that fails.

`card_exists_fails_le` (`Proofs.Accumulation.Hash.CertificateLog.Bound`) adds the step's error
over `L` restricted adversaries. Here one adversary against the step runs the log adversary, the
final check and the compiled verifier on each of the first `L` entries, and outputs the first
entry that fails. Which entry fails is a function of the answers it received, so the output costs
no query. The step's error is paid once, at `L · verifyCalls` more queries.

Failure is judged on one trace for every entry: the trace of the log adversary, the final check
and the `L` verifications (`checkedLog`). On a trace with no tree escape that holds those
verifications already, the outcome an entry names is the same as on the trace of the log
adversary and the final check alone (`extracts_of_not_firstFail`), which is the trace the
chain's extractor reads.

The soundness of one compiled step, `CompiledStep.SoundWithin`, is a hypothesis of every theorem
here, for any error `err`. Nothing else is assumed.

* `FailsOn C₀ ec O tr e`: the verifier accepts the entry `e` on `O`, and the outcome `e` names
  on `tr` followed by the verifier's calls does not have `Extracts`. `fails_iff_failsOn`:
  `Fails` against an adversary is `FailsOn` at its trace and its output. `failsOn_congr`: it
  depends on `O` through the answers of the verifier's calls on `e`.
* `checkedLog A G picks L`: the log adversary, the final check and the compiled verifier on each
  of the first `L` entries of `picks`, with the result of `A`.
* `firstFail C₀ ec A G picks L`: **the adversary that outputs the first failing entry.**
  `fails_firstFail`: the step fails against it wherever some one of the entries fails.
* `card_exists_failsOn_le`: **no union over certificates.** Over a uniform permutation, some one
  of the first `L` entries fails on at most an `err (Q + g + L · verifyCalls)` share.
* `chainFirstError`, `PicksFirstBad`, `card_picksFirstBad_le`: the bad event of any list of
  entries inside any final check, a failure against `firstFail` or a tree escape, and its share,
  with the step's error once.
* `ChainFirstBad`, `chainFirstBad_iff_picksFirstBad`, `card_chainFirstBad_le`,
  `CertChain.extract_sat_of_not_chainFirstBad`: the case of a chain's entries, and extraction
  off it.
* `certChain_sound_firstFail`: **a chain is sound within one step error.** The share of the
  permutations on which the check of a chain of at most `bound` certificates accepts and the
  extractor's witnesses for some certificate do not satisfy the system is at most
  `err (Q + chainCalls + bound · verifyCalls)` plus the two tree escapes.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ} {α : Type}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {G : α → BlockComp F r c Bool}
  {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}

/-! ## Failure of one entry on a table and a trace -/

variable (Z) in
/-- **The entry `e` fails on `O` after the trace `tr`**: the compiled verifier accepts `e` on
`O`, and the outcome that `e` names on `O` and `tr` followed by the verifier's calls does not
have `Extracts`. -/
def FailsOn (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block F r c → Block F r c) (tr : List (PermQuery (Block F r c) × Block F r c))
    (e : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof) : Prop :=
  (Z.verify e.1 e.2.1 e.2.2).run O = true ∧
    ¬ Extracts Z.step C₀ Z.coords ec (Z.outcome O
      (tr ++ ((Z.verify e.1 e.2.1 e.2.2).trace O).map fun p => (Sum.inl p.1, p.2))
      e.1 e.2.1 e.2.2)

omit [Fintype F] [Fintype K] in
/-- The step fails against an adversary exactly when the adversary's output fails on the
permutation after the adversary's trace. -/
theorem fails_iff_failsOn (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (B : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (σ : Perm (Block F r c)) :
    Z.Fails C₀ ec B σ ↔ Z.FailsOn C₀ ec σ (B.trace (answer σ)) (B.run (answer σ)) := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  rw [Fails, FailsOn, game, OracleComp.run_bind, OracleComp.run_mapQuery, OracleComp.trace_bind,
    OracleComp.trace_mapQuery, hσ]

omit [Fintype F] [Fintype K] in
/-- **Failure reads the table through the verifier's calls.** A table that gives every call of
the compiled verifier on `e` the answer `O` gives has the same failure of `e` after any trace. -/
theorem failsOn_congr (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    {O O' : Block F r c → Block F r c} (tr : List (PermQuery (Block F r c) × Block F r c))
    {e : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}
    (h : ∀ p ∈ (Z.verify e.1 e.2.1 e.2.2).trace O, O' p.1 = p.2) :
    Z.FailsOn C₀ ec O' tr e ↔ Z.FailsOn C₀ ec O tr e := by
  have hc := Z.challengesOn_congr e.1 e.2.1 e.2.2 fun p hp =>
    h p (mem_trace_verify_transcript Z O e.1 e.2.1 e.2.2 hp)
  simp only [FailsOn, OracleComp.run_eq_of_trace h, OracleComp.trace_eq_of_trace h, outcome, hc]

/-! ## The log, checked entry by entry -/

variable (Z) in
/-- The log adversary `A`, the final check `G` on its output, then the compiled verifier on each
of the first `L` entries that `picks` names in it. The result is the output of `A`. -/
noncomputable def checkedLog (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) α :=
  A.bind fun o => ((G o).mapQuery Sum.inl).bind fun _ =>
    ((Z.verifyAll ((picks o).take L)).mapQuery Sum.inl).bind fun _ => .pure o

variable {picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)} {L : ℕ}

omit [Fintype F] [Fintype K] [DecidableEq K] in
theorem run_checkedLog (O : PermQuery (Block F r c) → Block F r c) :
    (Z.checkedLog A G picks L).run O = A.run O := by
  simp [checkedLog]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The trace of the checked log is the trace of the log adversary and the final check, then the
calls of the compiled verifier on each of the first `L` entries. -/
theorem trace_checkedLog (O : PermQuery (Block F r c) → Block F r c) :
    (Z.checkedLog A G picks L).trace O = (logGame A G).trace O ++
      ((Z.verifyAll ((picks (A.run O)).take L)).trace (O ∘ Sum.inl)).map
        fun p => (Sum.inl p.1, p.2) := by
  simp [checkedLog, logGame, OracleComp.trace_bind, OracleComp.trace_mapQuery, OracleComp.trace]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The checked log asks at most the queries of the log adversary, a bound on the final check's
that holds on every output, and `verifyCalls r` an entry. -/
theorem checkedLog_queryBound (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    {Q g : ℕ} (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g) :
    (Z.checkedLog A G picks L).QueryBound (Q + g + L * Z.verifyCalls r) := by
  have hall : ∀ o, (Z.verifyAll (r := r) ((picks o).take L)).QueryBound (L * Z.verifyCalls r) :=
    fun o => (Z.queryBound_verifyAll hr hw hmid _).mono
      (Nat.mul_le_mul_right _ (List.length_take_le ..))
  refine (hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun o (_ : True) =>
    ((hG o).mapQuery Sum.inl).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun _ (_ : True) => ((hall o).mapQuery Sum.inl).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _)
        fun _ (_ : True) => OracleComp.QueryBound.pure o 0).mono ?_
  omega

/-! ## The adversary that outputs the first failing entry -/

variable (Z) in
/-- The entry with every field zero, the output of `firstFail` where no entry fails. -/
def zeroEntry : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof :=
  (⟨0, 0, fun _ => ⟨0, ⟨0, 0, 0, 0, 0⟩⟩⟩, ⟨0, ⟨0, 0, 0, 0, 0⟩⟩,
    ⟨0, 0, 0, 0, fun _ => (0, []), fun _ _ => (0, [])⟩)

variable (Z) in
open Classical in
/-- The first entry of `es` that fails on `O` after `tr`, and the zero entry where none does. -/
noncomputable def firstFailing (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block F r c → Block F r c) (tr : List (PermQuery (Block F r c) × Block F r c))
    (es : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) :
    Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof :=
  (es.find? fun e => decide (Z.FailsOn C₀ ec O tr e)).getD Z.zeroEntry

variable (Z) in
/-- **The adversary that outputs the first failing entry**: run the checked log, and output the
first of the first `L` entries of `picks` that fails after the checked log's trace, read from the
answers received. It asks the queries of the checked log. -/
noncomputable def firstFail (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α) (G : α → BlockComp F r c Bool)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ) :
    OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof) :=
  (Z.checkedLog A G picks L).readBack (Sum.elim id id) fun O =>
    Z.firstFailing C₀ ec (O ∘ Sum.inl) ((Z.checkedLog A G picks L).trace O)
      ((picks ((Z.checkedLog A G picks L).run O)).take L)

variable {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}

omit [Fintype F] [Fintype K] in
theorem trace_firstFail (O : PermQuery (Block F r c) → Block F r c) :
    (Z.firstFail C₀ ec A G picks L).trace O = (Z.checkedLog A G picks L).trace O :=
  OracleComp.trace_readBack ..

omit [Fintype F] [Fintype K] in
/-- **The output of `firstFail` is the first failing entry**, on every table: which entry fails
depends on the table through the answers of the checked log's trace. -/
theorem run_firstFail (O : PermQuery (Block F r c) → Block F r c) :
    (Z.firstFail C₀ ec A G picks L).run O =
      Z.firstFailing C₀ ec (O ∘ Sum.inl) ((Z.checkedLog A G picks L).trace O)
        ((picks (A.run O)).take L) := by
  rw [firstFail, OracleComp.run_readBack _ _ fun O' h => ?_, run_checkedLog]
  rw [OracleComp.trace_eq_of_trace h, OracleComp.run_eq_of_trace h, run_checkedLog]
  unfold firstFailing
  congr 1
  refine List.find?_congr fun e he => decide_eq_decide.mpr (failsOn_congr C₀ ec _ fun p hp => ?_)
  refine h (Sum.inl p.1, p.2) ?_
  rw [trace_checkedLog]
  exact List.mem_append_right _ (List.mem_map.mpr ⟨p, Z.mem_trace_verifyAll _ he hp, rfl⟩)

omit [Fintype F] [Fintype K] in
/-- **The step fails against `firstFail` wherever an entry fails.** If some one of the first `L`
entries fails on `σ` after the checked log's trace, the compiled step fails against `firstFail`
on `σ`. -/
theorem fails_firstFail
    (h : ∃ e ∈ (picks (A.run (answer σ))).take L,
      Z.FailsOn C₀ ec σ ((Z.checkedLog A G picks L).trace (answer σ)) e) :
    Z.Fails C₀ ec (Z.firstFail C₀ ec A G picks L) σ := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  rw [fails_iff_failsOn, trace_firstFail, run_firstFail, hσ, firstFailing]
  obtain ⟨e, he, hfe⟩ := h
  classical
  cases hfind : ((picks (A.run (answer σ))).take L).find? fun e =>
      decide (Z.FailsOn C₀ ec σ ((Z.checkedLog A G picks L).trace (answer σ)) e) with
  | none =>
    have := List.find?_eq_none.mp hfind e he
    simp only [decide_eq_true_eq] at this
    exact absurd hfe this
  | some e' =>
    have := List.find?_some hfind
    simpa only [Option.getD_some, decide_eq_true_eq] using this

omit [Fintype K] in
/-- **Off a failure against `firstFail` every checked entry's outcome has `Extracts`** on the
trace of the log adversary followed by the final check, when that trace has no escape of
`treeEsc` for either tree and holds the calls of the compiled verifier on each of the first `L`
entries, for every entry among them that the verifier accepts. -/
theorem extracts_of_not_firstFail (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)))
    (hEa : ¬ TraceEscapes (treeEsc roots (digestOf Z.acc.digest)) []
      ((logGame A G).trace (answer σ)))
    (hin : ∀ o ∈ (picks (A.run (answer σ))).take L, ∀ p ∈ (Z.verify o.1 o.2.1 o.2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    {e : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}
    (he : e ∈ (picks (A.run (answer σ))).take L)
    (hacc : (Z.verify e.1 e.2.1 e.2.2).run σ = true)
    (hnf : ¬ Z.Fails C₀ ec (Z.firstFail C₀ ec A G picks L) σ) :
    Extracts Z.step C₀ Z.coords ec
      (Z.outcome σ ((logGame A G).trace (answer σ)) e.1 e.2.1 e.2.2) := by
  have hσ : answer σ ∘ Sum.inl = (σ : Block F r c → Block F r c) := rfl
  by_contra hext
  refine hnf (fails_firstFail ⟨e, he, hacc, ?_⟩)
  rw [trace_checkedLog, hσ, List.append_assoc, Z.outcome_append_of_mem hfl hfn hal han
    (fun e he => OracleComp.eq_of_mem_trace he) (fun x hx => ?_) hEf hEa]
  · exact hext
  · rcases List.mem_append.mp hx with hx | hx
    · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
      obtain ⟨o, ho, hpo⟩ := Z.exists_of_mem_trace_verifyAll _ hp
      exact hin o ho p hpo
    · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
      exact hin e he p hp

omit [Fintype K] in
open Classical in
/-- The compiled step, sound within `err`, fails against `firstFail` on at most an
`err (Q + g + L · verifyCalls r)` share of the permutations. -/
theorem card_fails_firstFail_le {err : ℕ → ℝ} (hsound : Z.SoundWithin C₀ ec r err)
    (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) {Q g : ℕ}
    (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ) :
    (#{σ : Perm (Block F r c) | Z.Fails C₀ ec (Z.firstFail C₀ ec A G picks L) σ} : ℝ) ≤
      err (Q + g + L * Z.verifyCalls r) * (Fintype.card (Block F r c)).factorial :=
  (div_le_iff₀ (Nat.cast_pos.mpr (Nat.factorial_pos _))).mp
    (hsound _ _ ((checkedLog_queryBound hr hw hmid hA hG).readBack _ _))

omit [Fintype K] in
open Classical in
/-- **No union over certificates** (ePrint 2023/1646, Theorem 1). If the compiled step is sound
within `err`, then against a log adversary of at most `Q` queries whose final check asks at most
`g`, the share of the permutations on which some one of the first `L` entries fails after the
checked log's trace is at most `err (Q + g + L · verifyCalls r)`, with no factor `L` on the
error. -/
theorem card_exists_failsOn_le {err : ℕ → ℝ} (hsound : Z.SoundWithin C₀ ec r err)
    (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) {Q g : ℕ}
    (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ) :
    (#{σ : Perm (Block F r c) | ∃ e ∈ (picks (A.run (answer σ))).take L,
        Z.FailsOn C₀ ec σ ((Z.checkedLog A G picks L).trace (answer σ)) e} : ℝ) ≤
      err (Q + g + L * Z.verifyCalls r) * (Fintype.card (Block F r c)).factorial :=
  le_trans (Nat.cast_le.mpr (card_le_card fun _ hσ =>
      mem_filter.mpr ⟨mem_univ _, fails_firstFail (mem_filter.mp hσ).2⟩))
    (card_fails_firstFail_le hsound hr hw hmid hA hG picks L)

/-! ## A list of entries inside a final check -/

variable (Z) in
/-- **The error of at most `bound` certificates at `N` queries, with one step error for all of
them**, at rate `r`: the step's error once, at `N` queries and `verifyCalls r` more a
certificate, and the share of the permutations with a tree escape at the digest of each tree. -/
noncomputable def chainFirstError (r : ℕ) (roots : Finset (Fin c → F)) (err : ℕ → ℝ)
    (bound N : ℕ) : ℝ :=
  err (N + bound * Z.verifyCalls r) + (treeEscapeShare F r c roots Z.fresh.digest N : ℝ) +
    (treeEscapeShare F r c roots Z.acc.digest N : ℝ)

variable (Z) in
/-- **The bad event of a list of entries inside a final check, with one adversary for the list**:
the step fails against `firstFail` on the first `L` entries that `picks` names, or the trace of
the adversary followed by the final check has an escape of `treeEsc` at the digest of either
tree. The entries need not be a chain: no entry's statement is related to another's. -/
def PicksFirstBad (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (roots : Finset (Fin c → F)) (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ)
    (σ : Perm (Block F r c)) : Prop :=
  Z.Fails C₀ ec (Z.firstFail C₀ ec A G picks L) σ ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
      ((logGame A G).trace (answer σ))

omit [Fintype K] in
open Classical in
/-- **The bad event of a list of entries is rare, with no factor in their number.** If the
compiled step is sound within `err`, then against a log adversary of at most `Q` queries whose
final check asks at most `g`, the bad event of the first `L` entries that `picks` names has at
most a `chainFirstError` share of the permutations at `Q + g` queries: the step's error once, at
`L · verifyCalls r` more queries, and the two tree escapes. -/
theorem card_picksFirstBad_le {err : ℕ → ℝ} (hsound : Z.SoundWithin C₀ ec r err)
    (roots : Finset (Fin c → F)) (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r)
    (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) {Q g : ℕ}
    (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g)
    (picks : α → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)) (L : ℕ) :
    (#{σ : Perm (Block F r c) | Z.PicksFirstBad C₀ ec roots A G picks L σ} : ℝ) ≤
      Z.chainFirstError r roots err L (Q + g) * (Fintype.card (Block F r c)).factorial := by
  have hgame := logGame_queryBound hA hG
  have hfails := card_fails_firstFail_le hsound hr hw hmid hA hG picks L
  have hescF := card_treeEscapes_digestOf_le roots hfr hgame
  have hescA := card_treeEscapes_digestOf_le roots har hgame
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      Z.PicksFirstBad C₀ ec roots A G picks L σ) ⊆
      ((univ.filter fun σ : Perm (Block F r c) =>
          Z.Fails C₀ ec (Z.firstFail C₀ ec A G picks L) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
            ((logGame A G).trace (answer σ))) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
            ((logGame A G).trace (answer σ)) := by
    intro σ hσ
    simp only [mem_union, mem_filter, mem_univ, true_and]
    rcases (mem_filter.mp hσ).2 with h | h | h
    · exact Or.inl (Or.inl h)
    · exact Or.inl (Or.inr h)
    · exact Or.inr h
  have hcard := (card_le_card hsub).trans
    ((card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  rw [chainFirstError, add_mul, add_mul]
  linarith

omit [Fintype K] in
/-- **Off the bad event every checked entry's outcome has `Extracts`** on the trace of the log
adversary followed by the final check, when that trace holds the calls of the compiled verifier
on each of the first `L` entries, for every entry among them that the verifier accepts. -/
theorem extracts_of_not_picksFirstBad (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots)
    (hgood : ¬ Z.PicksFirstBad C₀ ec roots A G picks L σ)
    (hin : ∀ o ∈ (picks (A.run (answer σ))).take L, ∀ p ∈ (Z.verify o.1 o.2.1 o.2.2).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    {e : Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof}
    (he : e ∈ (picks (A.run (answer σ))).take L)
    (hacc : (Z.verify e.1 e.2.1 e.2.2).run σ = true) :
    Extracts Z.step C₀ Z.coords ec
      (Z.outcome σ ((logGame A G).trace (answer σ)) e.1 e.2.1 e.2.2) := by
  simp only [PicksFirstBad, not_or] at hgood
  exact extracts_of_not_firstFail hfl hfn hal han hgood.2.1 hgood.2.2 hin he hacc hgood.1

/-! ## A chain inside a final check -/

variable (Z) in
/-- **The bad event of a chain inside a final check, with one adversary for the chain**: the step
fails against `firstFail` on the chain's first `bound` certificates, or the trace of the
adversary followed by the final check has an escape of `treeEsc` at the digest of either tree. -/
def ChainFirstBad (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (roots : Finset (Fin c → F)) (A : OracleComp (PermQuery (Block F r c)) (Block F r c) α)
    (G : α → BlockComp F r c Bool) (log : α → Z.CertChain) (bound : ℕ)
    (σ : Perm (Block F r c)) : Prop :=
  Z.Fails C₀ ec
      (Z.firstFail C₀ ec A G (fun o => Z.chain (log o).start (log o).certs) bound) σ ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.fresh.digest)) []
      ((logGame A G).trace (answer σ)) ∨
    TraceEscapes (treeEsc roots (digestOf (r := r) Z.acc.digest)) []
      ((logGame A G).trace (answer σ))

omit [Fintype K] in
/-- The bad event of a chain with one adversary is that of its entries. -/
theorem chainFirstBad_iff_picksFirstBad (log : α → Z.CertChain) (bound : ℕ) :
    Z.ChainFirstBad C₀ ec roots A G log bound σ ↔
      Z.PicksFirstBad C₀ ec roots A G (fun o => Z.chain (log o).start (log o).certs) bound σ :=
  Iff.rfl

omit [Fintype K] in
open Classical in
/-- **The bad event of a chain is rare, with no factor in the number of certificates.** If the
compiled step is sound within `err`, then against a log adversary of at most `Q` queries whose
final check asks at most `g`, the bad event of a chain has at most a `chainFirstError` share of
the permutations at `Q + g` queries. -/
theorem card_chainFirstBad_le {err : ℕ → ℝ} (hsound : Z.SoundWithin C₀ ec r err)
    (roots : Finset (Fin c → F)) (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r)
    (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize) {Q g : ℕ}
    (hA : A.QueryBound Q) (hG : ∀ o, (G o).QueryBound g) (log : α → Z.CertChain) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | Z.ChainFirstBad C₀ ec roots A G log bound σ} : ℝ) ≤
      Z.chainFirstError r roots err bound (Q + g) *
        (Fintype.card (Block F r c)).factorial :=
  card_picksFirstBad_le hsound roots hfr har hr hw hmid hA hG
    (fun o => Z.chain (log o).start (log o).certs) bound

omit [Fintype K] in
/-- **Extraction off the bad event.** On a permutation where a chain's check accepts, the trace
of the adversary followed by the final check holds that check's calls, and the chain's bad event
with one adversary does not occur, the chain's extractor returns fresh witnesses that satisfy
the system with the public inputs of every certificate. -/
theorem CertChain.extract_sat_of_not_chainFirstBad (hl : 0 < l₂)
    (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (log : α → Z.CertChain) {bound : ℕ}
    (hrun : ((log (A.run (answer σ))).checkM bound).run σ = true)
    (hin : ∀ p ∈ ((log (A.run (answer σ))).checkM bound).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A G).trace (answer σ))
    (hgood : ¬ Z.ChainFirstBad C₀ ec roots A G log bound σ) :
    List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws)
      (log (A.run (answer σ))).certs
      ((log (A.run (answer σ))).extract C₀ ec σ ((logGame A G).trace (answer σ))) := by
  simp only [ChainFirstBad, not_or] at hgood
  obtain ⟨hL, hver, -⟩ := (CertChain.run_checkM σ bound _).mp hrun
  have htake : (Z.chain (log (A.run (answer σ))).start (log (A.run (answer σ))).certs).take
      bound = Z.chain (log (A.run (answer σ))).start (log (A.run (answer σ))).certs :=
    List.take_of_length_le (by rw [Z.length_chain]; exact hL)
  refine CertChain.extract_sat hl C₀ ec hal han had har
    (fun e he => OracleComp.eq_of_mem_trace he) hgood.2.2 hrun
    (fun p hp => mem_known.mpr (Or.inr ⟨_, hin p hp, rfl⟩)) fun o ho => ?_
  exact extracts_of_not_firstFail
    (picks := fun o => Z.chain (log o).start (log o).certs) hfl hfn hal han hgood.2.1 hgood.2.2
    (fun o' ho' p hp => hin p (CertChain.mem_trace_checkM_verify σ hL (htake ▸ ho') hp))
    (htake.symm ▸ ho) (hver o ho) hgood.1

omit [Fintype K] in
open Classical in
/-- **A chain of certificates is sound within one step error.** Let the compiled step be sound
within `err`, with at least one old place. Against a log adversary of at most `Q` queries, the
share of the permutations on which the check of its chain accepts, with at most `bound`
certificates, and the extractor's witnesses for some certificate do not satisfy the system with
that certificate's public inputs is at most `chainFirstError` at `Q + chainCalls r bound`
queries: the step's error once, at `bound · verifyCalls r` more queries, plus the share with a
tree escape at each tree's digest. The extractor reads the trace of the adversary followed by
the check. -/
theorem certChain_sound_firstFail (hl : 0 < l₂) {err : ℕ → ℝ}
    (hsound : Z.SoundWithin C₀ ec r err) (hfl : Z.fresh.leafRoot ∈ roots)
    (hfn : Z.fresh.nodeRoot ∈ roots) (hal : Z.acc.leafRoot ∈ roots)
    (han : Z.acc.nodeRoot ∈ roots) (hfr : Z.fresh.digest ≤ r) (had : 0 < Z.acc.digest)
    (har : Z.acc.digest ≤ r) (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (log : α → Z.CertChain) (bound : ℕ) :
    (#{σ : Perm (Block F r c) | ((log (A.run (answer σ))).checkM bound).run σ = true ∧
        ¬ List.Forall₂ (fun (C : Z.Certificate) ws => Z.step.system.FamilySat C.xs ws)
          (log (A.run (answer σ))).certs
          ((log (A.run (answer σ))).extract C₀ ec σ
            ((logGame A fun o => (log o).checkM bound).trace (answer σ)))} : ℝ) ≤
      Z.chainFirstError r roots err bound (Q + Z.chainCalls r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, ((log o).checkM (r := r) bound).QueryBound (Z.chainCalls r bound) := fun o =>
    CertChain.queryBound_checkM hr hw hmid bound (log o)
  refine le_trans ?_ (card_chainFirstBad_le hsound roots hfr har hr hw hmid hA hG log bound)
  refine Nat.cast_le.mpr (card_le_card fun σ hσ => ?_)
  obtain ⟨hrun, hbad⟩ := (mem_filter.mp hσ).2
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  by_contra hgood
  exact hbad (CertChain.extract_sat_of_not_chainFirstBad hl hfl hfn hal han had har log hrun
    (fun p hp => mem_trace_logGame (answer σ) hp) hgood)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
