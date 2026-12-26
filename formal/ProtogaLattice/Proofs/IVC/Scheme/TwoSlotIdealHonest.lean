import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealAbstract

/-!
# The extractor of one certificate on an honest certificate whose fresh words the trace holds

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". `idealExtract_sat` says that the extractor of one certificate returns
witnesses that satisfy the system. For a certificate whose fresh root is the commitment to the
base codewords of given witnesses, on a trace that holds the calls of recomputing that
commitment, the extractor returns those witnesses: the words it reads under the root are the
codewords, and a base codeword within the radius of a codeword is that codeword.

* `CompiledStep.readFresh_freshCommit`: the fresh words that a trace gives a commitment whose
  calls it holds are the committed codewords.
* `idealExtract_fresh`: **the extractor of one certificate returns the witnesses whose codewords
  the trace gives the certificate's fresh root.**
* `card_le_idealError`: an event inside both kinds' bad events has at most an `idealError`
  share of the permutations.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}
  {tr : List (PermQuery (Block F r c) × Block F r c)}

/-- **The fresh words read under an honest commitment are the committed codewords.** On a trace
of `σ` with no escape of `treeEsc` that holds the calls of recomputing the commitment to the
base codewords of the witnesses `ws`, in a fresh tree with a leaf for every symbol, the fresh
words that the trace gives that commitment are the codewords of `ws`. -/
theorem readFresh_freshCommit (hfl : Z.fresh.leafRoot ∈ roots) (hfn : Z.fresh.nodeRoot ∈ roots)
    (hfd : 0 < Z.fresh.digest) (hfr : Z.fresh.digest ≤ r) (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hEf : ¬ TraceEscapes (treeEsc roots (digestOf Z.fresh.digest)) [] tr)
    (hn : 2 ^ ν ≤ Z.fresh.arity ^ Z.freshHeight) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ws : Fin Z.fresh.width → Fin k → F)
    (hin : ∀ p ∈ (Z.fresh.commitM Z.freshHeight (C₀.encodeRows ws)).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ tr) :
    Z.readFresh tr (freshCommit Z.fresh σ Z.freshHeight C₀ ws) =
      fun a => cubeWord ν (C₀.enc (ws a)) := by
  funext a p
  have hread := Z.fresh.readWord_eq_of_opensOn (n := 2 ^ ν) (h := Z.freshHeight)
    (rt := freshCommit Z.fresh σ Z.freshHeight C₀ ws) hfl hfn hfd hfr htr hEf
    (j := binEquiv ν p)
    ⟨_, Z.fresh.map_fst_openAt σ hn _ _, fun q hq => mem_known.mpr (Or.inr ⟨_, hin q
      (Z.fresh.mem_trace_commitM_of_openAt σ hn _ _ hq), rfl⟩),
      Z.fresh.verifiesOn_openAt σ hn _ _⟩
  simp [readFresh, hread, cubeWord, LinearCode.encodeRows]

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Protocols.IVC

open Finset Equiv ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {T : Types} {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  [Fintype F] [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ} {PD AD ED : Type}
  {hl : 0 < l₂} {P : Type}

omit [Fintype F] [Fintype K] in
/-- **The extractor of one certificate returns the witnesses whose codewords the trace gives
the certificate's fresh root.** On a trace of `σ`, from a witness near the new accumulator of a
good certificate, when the fresh words read under the certificate's fresh root are the base
codewords of the witnesses `ws` and the step's radius is below a distance of the base code,
`idealExtract` returns `ws`, in order. -/
theorem idealExtract_fresh {C₀ : Code.LinearCode F k (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {σ : Perm (Block F r c)} {tr : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) {kind : CircuitKind} {C : (Zs kind).Entry}
    {W : AccWitness K k ν} (hC : (Zs kind).EntryGood C₀ ec σ tr C)
    (hW : (Zs kind).AccNear tr C.2.1 W) {d : ℕ}
    (hdist : HasDist (C₀.words : Set (Fin (2 ^ ν) → F)) d) (hrad : (Zs kind).step.radius < d)
    {ws : Fin (Zs kind).fresh.width → Fin k → F}
    (hread : (Zs kind).readFresh tr C.1.freshRoot = fun a => cubeWord ν (C₀.enc (ws a))) :
    (idealExtract hl C₀ ec tr kind C W).1 = List.ofFn ws := by
  obtain ⟨hacc, hin, hext⟩ := hC
  have hch : (Zs kind).challengesOn (traceAnswer tr) C.1 C.2.1 C.2.2 =
      (Zs kind).challengesOn σ C.1 C.2.1 C.2.2 :=
    challengesOn_congr (Zs kind) C.1 C.2.1 C.2.2 fun e he => by
      rw [traceAnswer_of_mem htr
        (hin e (mem_trace_verify_transcript (Zs kind) _ C.1 C.2.1 C.2.2 he))]
      exact (OracleComp.eq_of_mem_trace he).symm
  have hout : (Zs kind).outcome (traceAnswer tr) tr C.1 C.2.1 C.2.2 =
      (Zs kind).outcome σ tr C.1 C.2.1 C.2.2 := by
    simp only [outcome, hch]
  obtain ⟨-, -, -, -, -, hclaim, -⟩ := ((Zs kind).verify_run σ _ _ _).mp hacc
  have hc : ((Zs kind).outcome σ tr C.1 C.2.1 C.2.2).newClaim (Zs kind).step = C.2.1.claim :=
    hclaim.symm
  obtain ⟨ws', oldWs, hfound, -, hnear, -⟩ := hext W.word (by rw [hc]; exact hW.1) hW.2
  simp only [idealExtract, hout, hfound]
  refine congrArg List.ofFn (funext fun a => ?_)
  have hna : hammingDist (cubeWord ν (C₀.enc (ws' a))) (cubeWord ν (C₀.enc (ws a))) ≤
      (Zs kind).step.radius := by
    have := hnear a
    rwa [show ((Zs kind).outcome σ tr C.1 C.2.1 C.2.2).input.fresh a =
      cubeWord ν (C₀.enc (ws a)) from congrFun hread a] at this
  rw [hammingDist_cubeWord] at hna
  have henc : C₀.enc (ws' a) = C₀.enc (ws a) := by
    by_contra hne
    exact absurd (hdist _ ⟨_, rfl⟩ _ ⟨_, rfl⟩ hne) (by omega)
  rw [← C₀.dec_enc (ws' a), henc, C₀.dec_enc]

section Sound

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (Claim T (P × IdealFinal (idealShape Zs PD AD ED hl)))}

omit [Fintype K] [DecidableEq PD] [DecidableEq AD] [DecidableEq ED] in
open Classical in
/-- **An event inside both kinds' bad events has at most an `idealError` share of the
permutations**: for each kind's compiled step sound within `err kind` and an adversary of at
most `Q` queries, the permutations with an event that implies the bad event of a kind's checked
certificates with one adversary (`CompiledStep.PicksFirstBad`) are at most `idealError` at
`Q + idealCalls r bound` queries times the number of permutations. -/
theorem card_le_idealError {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec r (err kind))
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ)
    (Bad : Perm (Block F r c) → Prop)
    (hbad : ∀ σ, Bad σ → ∃ kind, (Zs kind).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
      (idealPicks kind) (bound kind + 1) σ) :
    (#{σ : Perm (Block F r c) | Bad σ} : ℝ) ≤
      idealError Zs r roots err bound (Q + idealCalls Zs r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, (idealClaimCheckM (Zs := Zs) (PD := PD) (AD := AD) (ED := ED) (hl := hl)
      (T := T) (P := P) (r := r) bound o).QueryBound (idealCalls Zs r bound) := fun o =>
    queryBound_idealCheckM hr hw hmid bound _
  have hlight := card_picksFirstBad_le (hstep .light) roots (hfr .light) (har .light) hr
    (hw .light) (hmid .light) hA hG (idealPicks .light) (bound .light + 1)
  have hrefresh := card_picksFirstBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh)
    hr (hw .refresh) (hmid .refresh) hA hG (idealPicks .refresh) (bound .refresh + 1)
  have hsub : (univ.filter fun σ : Perm (Block F r c) => Bad σ) ⊆
      (univ.filter fun σ : Perm (Block F r c) =>
        (Zs .light).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound) (idealPicks .light)
          (bound .light + 1) σ) ∪
      univ.filter fun σ : Perm (Block F r c) =>
        (Zs .refresh).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
          (idealPicks .refresh) (bound .refresh + 1) σ := by
    intro σ hσ
    obtain ⟨kind, hk⟩ := hbad σ (mem_filter.mp hσ).2
    simp only [mem_union, mem_filter, mem_univ, true_and]
    cases kind
    exacts [Or.inl hk, Or.inr hk]
  have hcast := (Nat.cast_le (α := ℝ)).mpr ((card_le_card hsub).trans (card_union_le _ _))
  push_cast at hcast
  rw [idealError, add_mul]
  linarith

end Sound

end ProtogaLattice.Protocols.IVC
