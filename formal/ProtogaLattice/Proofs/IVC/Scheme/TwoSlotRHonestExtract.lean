import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRWalkExplicit
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRProverQueries
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdeal
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealHonest
import ProtogaLattice.Proofs.Security.Oracle.Warm

/-!
# The ideal scheme's extractor returns the honest run and no collision

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". `ideal_knowledgeSound_trace` bounds the permutations on which the extractor
of the ideal scheme returns neither a run on the schedule nor a collision of a fixed sponge. For the
honest prover as a function, run by a computation that also recomputes the commitment to the
fresh words of every certificate it makes, the extractor returns the honest run itself on all
but that share: the words it reads under a certificate's fresh root are the honest codewords,
so each certificate gives back the honest witnesses (`idealExtract_fresh`), and the walk on
them has no failing check (`extractionWith_honest`).

* `Book.certify_freshRoot`: an honest certificate's fresh root commits to the base codewords
  of its family's witnesses.
* `nodup_tailSet`: one uncertified step instance of a kind repeats no public input.
* `trailWith_honest`, `length_trailWith`: every state of a run's trail is honest, and the
  trail has one state more than the run has steps left.
* `computes_trailWith`, `computes_proveIdealWith_trail`: the honest ideal final proof is
  computed with the run's trail.
* `exists_honest_adversary`: **a computation of the honest claim whose trace holds the calls of
  recomputing the fresh commitment of every state and kind of the trail.**
* `idealExtractionOf_honest`: **off both kinds' bad events the extractor returns the honest
  run.**
* `ideal_honest_trace`, `ideal_honest_explicit`: **the permutations on which the extractor
  does not return the honest run are at most an `idealError` share**, and the same for the
  prover `X.prover lat` with the certifier `honestCertifier`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.OracleComp ProtogaLattice.RoK.Code
  ProtogaLattice.RoK.HashTree
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}

omit [NeZero q] in
/-- **An honest certificate's fresh root commits to the base codewords of its family's
witnesses**, for a correct certifier, a correct book and a set of step instances that is not
empty and satisfies the kind's system. -/
theorem Book.certify_freshRoot {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {G : R.Certifier} (hG : G.Correct R O C₀) {kind : CircuitKind} (b : R.Book kind)
    (hb : b.Correct R O C₀) {set : List (X.Pub × (Fin (2 ^ ℓz) → ZMod q))} (hset : set ≠ [])
    (hsat : ∀ e ∈ set, (R.steps kind).step.system.Sat e.1 e.2) :
    (b.certify G O set).1.1.freshRoot =
      freshCommit (R.steps kind).fresh O (R.steps kind).freshHeight C₀
        (family _ (set.map Prod.snd) 0) := by
  have hfam : (R.steps kind).step.system.FamilySat
      (family (R.steps kind).fresh.width (set.map Prod.fst) 0)
      (family (R.steps kind).fresh.width (set.map Prod.snd) 0) := fun a => by
    rw [family_map _ Prod.fst hset 0 (0, 0) a, family_map _ Prod.snd hset 0 (0, 0) a]
    exact hsat _ (family_mem _ hset _ a)
  have hstart : treeAccRelation (R.steps kind).acc O (R.steps kind).accHeight
      (R.steps kind).coords (C₀.extend K) (R.steps kind).step.system
      (b.acc.getD (R.startAcc O kind)).1 (b.acc.getD (R.startAcc O kind)).2 := by
    cases hacc : b.acc with
    | none => exact accRelation_dummy _ (C₀.extend K).onCube _
    | some aW => exact hb.acc aW hacc
  exact congrArg (·.freshRoot) (hG kind _ _ _ _ hfam hstart).1

variable [Fact (NonSquare q r)] [NeZero N]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A kind with at most one uncertified step instance repeats no public input among them. -/
theorem nodup_tailSet {ps : R.ProverState} (htracks : ps.Tracks R) (kind : CircuitKind)
    (h : ps.running.1.schedule.depths.get kind +
      (if kind = ps.running.1.schedule.previous then 1 else 0) ≤ 1) :
    ((R.tailSet ps kind).map Prod.fst).Nodup := by
  have hlen : ((R.tailSet ps kind).map Prod.fst).length ≤ 1 := by
    rw [List.length_map, tailSet, List.length_append, htracks.count]
    split_ifs at h ⊢ <;> simpa using h
  match hl : (R.tailSet ps kind).map Prod.fst, hlen with
  | [], _ => exact List.nodup_nil
  | [a], _ => exact List.nodup_singleton a
  | _ :: _ :: _, hlen => exact absurd hlen (by simp)

section Trail

variable {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {H : TwoSlot.Prover X.shape}
  {G : R.Certifier} {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}

/-- The trail of a run has one state more than the run has steps left. -/
theorem length_trailWith (H : TwoSlot.Prover X.shape) (G : R.Certifier)
    (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind) (D : ∀ k, R.Cert k)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (z0 : X.shape.State) :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
      (R.trailWith H G lay D O z0 i ps ωs).length = ωs.length + 1
  | [], _, _ => rfl
  | _ :: ωs, i, _ => congrArg (· + 1) (length_trailWith H G lay D O z0 ωs (i + 1) _)

variable (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R O C₀)
  (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
  (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
  (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
  (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)

include hb hsys hG hwidth hlay hgood hD correct in
/-- **Every state of the trail of an honest run is honest**: from an honest state after step
`i ≥ 1`, with witnesses valid along the run from `z_i` and a step count below `q`. -/
theorem trailWith_honest : ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
    ps.Honest R O C₀ lat z0 i → 1 ≤ i → i + ωs.length < q → R.ScheduledRun (afterFolds X.cap i) ps.zi ωs →
    ∀ p ∈ R.trailWith H G lay D O z0 i ps ωs, ∃ j, p.Honest R O C₀ lat z0 j
  | [], i, _, h, _, _, _, p, hp => ⟨i, by rwa [List.mem_singleton.mp hp]⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩, p, hp => by
    rcases List.mem_cons.mp hp with rfl | hp
    · exact ⟨i, h⟩
    · have next := R.advanceWith_honest hb hsys hG hwidth hlay hgood hD correct h hi
        (by simp only [List.length_cons] at fits; omega) ω (h.kindValid R hi valid)
      exact trailWith_honest ωs (i + 1) _ next (by omega)
        (by simp only [List.length_cons] at fits; omega) later p hp

end Trail

/-! ## The computation of the honest claim with its fresh commitments -/

section Computes

variable {e b : ℕ} (G : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → R.Certifier)
  (hS : ∀ kind, Computes e fun O : Block (ZMod q) rt cp → Block (ZMod q) rt cp =>
    R.startAcc O kind)
  (hG : ∀ kind xs ws a W, Computes b fun O => (G O).certify kind xs ws a W)
  (H : TwoSlot.Prover X.shape) (lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind)

include hS hG in
/-- The last state and the trail of the steps on `ωs` are computed within `e + b` calls a
step. -/
theorem computes_trailWith (D : ∀ k, R.Cert k) (z0 : X.shape.State) :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState),
      Computes (ωs.length * (e + b)) fun O =>
        (R.runWith H (G O) lay D O z0 i ps ωs, R.trailWith H (G O) lay D O z0 i ps ωs)
  | [], _, ps => ((Computes.const (ps, [ps])).mono (Nat.zero_le _)).congr fun _ => rfl
  | ω :: ωs, i, ps =>
    (((R.computes_advanceWith G hS hG H lay D z0 i ps ω).bind fun next =>
      (computes_trailWith D z0 ωs (i + 1) next).map fun p => (p.1, ps :: p.2)).mono (by
        rw [List.length_cons, Nat.succ_mul]
        omega)).congr fun _ => rfl

include hS hG in
/-- **The honest ideal final proof of a run of `n ≥ 1` steps is computed with the run's trail
within `(n + 1) (e + b)` calls**, under the hypotheses of `computes_proveWith`. -/
theorem computes_proveIdealWith_trail (D : ∀ k, R.Cert k) (z0 : X.shape.State)
    (ω : X.shape.Witness) (ωs : List X.shape.Witness) :
    Computes (((ω :: ωs).length + 1) * (e + b)) fun O =>
      (R.proveIdealWith H (G O) lay D O z0 (ω :: ωs),
        R.trailWith H (G O) lay D O z0 1 (R.firstWith H lay D z0 ω) ωs) :=
  (((R.computes_trailWith G hS hG H lay D z0 ωs 1 (R.firstWith H lay D z0 ω)).bind
    fun pt => (R.computes_final G hS hG pt.1).map fun f =>
      (some (⟨pt.1.running, pt.1.fresh, ((R.latticeFold H pt.1).1, R.blankStmt),
        ((R.latticeFold H pt.1).2.2, f.withExports R fun kind => (pt.1.book kind).exports)⟩ :
          FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal)), pt.2)).mono (by
            rw [List.length_cons]
            ring_nf
            omega)).congr fun _ => rfl

include hS hG in
/-- **A computation of the honest claim whose trace holds the calls of recomputing the fresh
commitment of every state and kind of the trail.** Let the default certificates `D` be computed
within `d` calls, the accumulators of `startAcc` within `e`, a certificate within `b`, and let
each kind's fresh commitment take at most `m` calls. For a run of `n ≥ 1` steps there is a
computation of at most `d + (n + 1) (e + b) + 2 n m` forward queries that returns, on every
permutation `σ`, the claim with the final proof `proveIdealWith`, and whose trace on `σ` holds,
for every state of the run's trail and every kind, the calls of `SpongeTree.commitM` on the
base codewords of the witnesses of the kind's uncertified step instances at that state. -/
theorem exists_honest_adversary {d m : ℕ}
    {D : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → ∀ k, R.Cert k}
    (hDc : Computes d D)
    (hm : ∀ kind, (R.steps kind).fresh.rootCalls rt (R.steps kind).freshHeight ≤ m)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) (z0 : X.shape.State) (ω : X.shape.Witness)
    (ωs : List X.shape.Witness) :
    ∃ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
      A.QueryBound (d + ((ω :: ωs).length + 1) * (e + b) + 2 * (ω :: ωs).length * m) ∧
      ∀ σ : Perm (Block (ZMod q) rt cp),
        A.run (answer σ) = ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
          R.proveIdealWith H (G σ) lay (D σ) σ z0 (ω :: ωs)⟩ ∧
        ∀ p ∈ R.trailWith H (G σ) lay (D σ) σ z0 1 (R.firstWith H lay (D σ) z0 ω) ωs,
          ∀ kind, ∀ c ∈ ((R.steps kind).fresh.commitM (R.steps kind).freshHeight
            (C₀.encodeRows (family _ ((R.tailSet p kind).map Prod.snd) 0))).trace σ,
            ((Sum.inl c.1, c.2) :
              PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) ∈
                A.trace (answer σ) := by
  have hc := (hDc.bind fun D' =>
    (R.computes_proveIdealWith_trail G hS hG H lay D' z0 ω ωs).map fun p =>
      ((⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0, p.1⟩ :
        Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)),
        p.2.flatMap fun st => [(st, CircuitKind.light), (st, CircuitKind.refresh)]))
  have hlen : ∀ l : List R.ProverState,
      (l.flatMap fun st => [(st, CircuitKind.light), (st, CircuitKind.refresh)]).length =
        2 * l.length := fun l => by
    induction l with
    | nil => rfl
    | cons a l ih =>
      rw [List.flatMap_cons, List.length_append, ih, List.length_cons]
      simp only [List.length_cons, List.length_nil]
      omega
  obtain ⟨A, hA, hrun⟩ := Computes.warm_forward (k := 2 * (ω :: ωs).length) (m := m)
    (hc.congr fun _ => rfl)
    (fun O => by
      dsimp only
      rw [hlen, R.length_trailWith]
      simp only [List.length_cons]
      omega)
    (fun pk : R.ProverState × CircuitKind =>
      (fun _ => ()) <$> (R.steps pk.2).fresh.commitM (r := rt) (R.steps pk.2).freshHeight
        (C₀.encodeRows (family _ ((R.tailSet pk.1 pk.2).map Prod.snd) 0)))
    (fun pk => (((R.steps pk.2).fresh.queryBound_commitM _ _).mono (hm pk.2)).map)
  refine ⟨A, hA, fun σ => ⟨(hrun σ).1, fun p hp kind c hc => ?_⟩⟩
  refine (hrun σ).2 (p, kind) (List.mem_flatMap.mpr ⟨p, hp, ?_⟩) c ?_
  · cases kind <;> simp
  · rw [OracleComp.trace_map]
    exact hc

end Computes

/-! ## The extractor on the honest claim -/

section Extract

variable [DecidableEq K] {H : TwoSlot.Prover X.shape}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {rd : ∀ kind, R.Layout kind}
  {lat : ∀ kind, X.Layout kind} {z0 : X.shape.State}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (Claim R.types (Slots X.shape.AccWitness × R.IdealFinal))}

/-- **Off both kinds' bad events the extractor returns the honest run.** Take the hypotheses of
`extractionWith_honest` on a permutation `σ` with a certifier that is correct on `σ`, trees
whose tags are among `roots` with a leaf for every symbol, and a step radius below a distance
of the base code. Let the adversary return the honest claim of a run on the schedule of `n ≥ 1`
steps with `n < q`, let its trace hold the calls of recomputing the fresh commitment of every state
and kind of the run's trail, let the ideal final verifier accept, and let no kind's uncertified step
instances at the end repeat a public input. If neither kind has the bad event of its checked
certificates with one adversary, the extractor on the trace of the adversary followed by the
verifier's calls returns the run's witnesses. -/
theorem idealExtractionOf_honest {σ : Perm (Block (ZMod q) rt cp)} {G : R.Certifier}
    {D : ∀ k, R.Cert k} (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps) (hG : G.Correct R σ C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (hcapq : X.cap < q) (hread : ∀ kind, R.StepReadsWith kind (fun C => lay C kind) (rd kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfd : ∀ kind, 0 < (R.steps kind).fresh.digest)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    {dist : ℕ} (hdist : HasDist (C₀.words : Set (Fin (2 ^ ν) → ZMod q)) dist)
    (hrad : ∀ kind, (R.steps kind).step.radius < dist)
    (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    {bound : CircuitKind → ℕ}
    (hclaim : A.run (answer σ) = ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
      R.proveIdealWith H G lay D σ z0 (ω :: ωs)⟩)
    (hwarm : ∀ p ∈ R.trailWith H G lay D σ z0 1 (R.firstWith H lay D z0 ω) ωs,
      ∀ kind, ∀ c ∈ ((R.steps kind).fresh.commitM (R.steps kind).freshHeight
        (C₀.encodeRows (family _ ((R.tailSet p kind).map Prod.snd) 0))).trace σ,
        ((Sum.inl c.1, c.2) : PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) ∈
          A.trace (answer σ))
    (hacc : R.IdealAccepts σ bound (A.run (answer σ)))
    (hnodup : ∀ kind, ((R.tailSet
      (R.runWith H G lay D σ z0 1 (R.firstWith H lay D z0 ω) ωs) kind).map Prod.fst).Nodup)
    (hgood : ∀ kind, ¬ (R.steps kind).PicksFirstBad C₀ ec roots A (idealClaimCheckM bound)
      (idealPicks kind) (bound kind + 1) σ) :
    R.idealExtractionOf rd C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
      (A.run (answer σ)) = .history (ω :: ωs) := by
  have htr : ∀ c ∈ (logGame A (idealClaimCheckM (F := ZMod q) (K := K) bound)).trace (answer σ),
      c.2 = answer σ c.1 := fun c hc => OracleComp.eq_of_mem_trace hc
  have hEf : ∀ kind, ¬ TraceEscapes
      (treeEsc roots (digestOf (r := rt) (R.steps kind).fresh.digest)) []
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)) := fun kind h =>
    hgood kind (Or.inr (Or.inl h))
  obtain ⟨hC, hL⟩ := checked_good_of_not_picksFirstBad hfl hfn hal han had har hacc.1.2.1 hgood
  have hfin : idealFinal (A.run (answer σ)) =
      (R.final G σ (R.runWith H G lay D σ z0 1 (R.firstWith H lay D z0 ω) ωs)).withExports R
        fun kind =>
          ((R.runWith H G lay D σ z0 1 (R.firstWith H lay D z0 ω) ωs).book kind).exports := by
    rw [hclaim]
    rfl
  rw [hfin] at hC hL
  have hq : 1 < q := by
    simp only [List.length_cons] at short
    omega
  have start := R.firstWith_honest (O := σ) (C₀ := C₀) hb hlay (fun _ _ _ => trivial)
    (D := D) (fun _ => trivial) correct (z0 := z0) hq ω valid.1
  have honest := R.trailWith_honest (D := D) hb hsys hG hwidth hlay (fun _ _ _ => trivial)
    (fun _ => trivial) correct ωs 1 _ start le_rfl (by
      simp only [List.length_cons] at short
      omega) valid.2
  show (R.ideal rd).extraction (idealExtract R.old C₀ ec
    ((logGame A (idealClaimCheckM bound)).trace (answer σ))) (A.run (answer σ)) = _
  rw [hclaim]
  refine R.extractionWith_honest (Rel := fun kind => (R.steps kind).AccNear
      ((logGame A (idealClaimCheckM bound)).trace (answer σ)))
    hb hsys hG hwidth hlay (fun _ _ _ => trivial) (fun _ => trivial) correct hcapq hread ω ωs
    valid short (fun p hp kind hne hmem W hW => ?_) (fun kind aW h => hL kind aW.1 aW.2 h)
    hnodup
  obtain ⟨j, hj⟩ := honest p hp
  have hsat := R.tailSet_sat hsys hj.tracks hj.books hj.one hj.sat kind
  have hEG := hC kind _ hmem
  refine ⟨idealExtract_fresh htr hEG hW hdist (hrad kind) ?_, (idealExtract_sat htr hEG hW).2⟩
  rw [Book.certify_freshRoot R hG (p.book kind) (hj.books kind) hne hsat]
  exact readFresh_freshCommit (hfl kind) (hfn kind) (hfd kind) (hfr kind) htr (hEf kind)
    (hnF kind) C₀ _ fun c hc => by
      rw [logGame, OracleComp.trace_bind]
      exact List.mem_append_left _ (hwarm p hp kind c hc)

open Classical in
/-- **The permutations on which the extractor does not return the honest run are at most an
`idealError` share.** Take a certifier and default certificates that are functions of the
permutation, with the certifier correct on every permutation, and the hypotheses of
`idealExtractionOf_honest` on every permutation, for an adversary of at most `Q` queries that
returns the honest claim of a run on the schedule of `n ≥ 1` steps with `n < q`, which the ideal
final verifier accepts, and a schedule after the run's `n − 1` folds with at most one uncertified
step instance a kind. With each kind's compiled step sound within `err kind`, the permutations on
which the extractor, on the trace of the adversary followed by the verifier's calls, returns
anything but the run's own witnesses are at most `idealError` at `Q + idealCalls rt bound` queries
times the number of permutations. A collision of a fixed sponge is among the outcomes that are
counted. -/
theorem ideal_honest_trace
    {G : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → R.Certifier}
    {D : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → ∀ k, R.Cert k} (hb : 2 ≤ X.b)
    (hsys : X.Compiles R.steps) (hG : ∀ σ : Perm (Block (ZMod q) rt cp), (G σ).Correct R σ C₀)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (correct : H.Correct X.config (limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (hcapq : X.cap < q) (hread : ∀ kind, R.StepReadsWith kind (fun C => lay C kind) (rd kind))
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfd : ∀ kind, 0 < (R.steps kind).fresh.digest)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    {dist : ℕ} (hdist : HasDist (C₀.words : Set (Fin (2 ^ ν) → ZMod q)) dist)
    (hrad : ∀ kind, (R.steps kind).step.radius < dist)
    (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (hend : ∀ kind, (afterFolds X.cap ((ω :: ωs).length - 1)).depths.get kind +
      (if kind = (afterFolds X.cap ((ω :: ωs).length - 1)).previous then 1 else 0) ≤ 1)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ)
    (hclaim : ∀ σ : Perm (Block (ZMod q) rt cp),
      A.run (answer σ) = ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
        R.proveIdealWith H (G σ) lay (D σ) σ z0 (ω :: ωs)⟩)
    (hwarm : ∀ σ : Perm (Block (ZMod q) rt cp),
      ∀ p ∈ R.trailWith H (G σ) lay (D σ) σ z0 1 (R.firstWith H lay (D σ) z0 ω) ωs,
      ∀ kind, ∀ c ∈ ((R.steps kind).fresh.commitM (R.steps kind).freshHeight
        (C₀.encodeRows (family _ ((R.tailSet p kind).map Prod.snd) 0))).trace σ,
        ((Sum.inl c.1, c.2) : PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) ∈
          A.trace (answer σ))
    (hacc : ∀ σ : Perm (Block (ZMod q) rt cp), R.IdealAccepts σ bound (A.run (answer σ))) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.idealExtractionOf rd C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ)) ≠ .history (ω :: ωs)} : ℝ) ≤
      idealError R.steps rt roots err bound (Q + idealCalls R.steps rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (card_le_idealError (T := R.types) (P := Slots X.shape.AccWitness) (Zs := R.steps)
      (PD := Fin 4 → Fin q) (AD := Fin 4 → Fin q) (ED := Fin 4 → Fin q) (hl := R.old) (A := A)
      (roots := roots) hstep hfr har hr hw hmid hA bound
      (fun σ => R.idealExtractionOf rd C₀ ec
        ((logGame A (idealClaimCheckM bound)).trace (answer σ)) (A.run (answer σ)) ≠
          .history (ω :: ωs)) fun σ hσ => ?_)
  · simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact hσ
  by_contra hnot
  refine hσ (R.idealExtractionOf_honest hb hsys (hG σ) hwidth hlay correct hcapq hread hfl hfn
    hal han hfd hfr had har hnF hdist hrad ω ωs valid short (hclaim σ) (hwarm σ) (hacc σ)
    (fun kind => ?_) fun kind hk => hnot ⟨kind, hk⟩)
  obtain ⟨honest, -⟩ := R.proveWith_honest (O := σ) (C₀ := C₀) (D := D σ) hb hsys (hG σ) hwidth
    hlay (fun _ _ _ => trivial) (fun _ => trivial) correct ω ωs valid short
  refine R.nodup_tailSet honest.tracks kind ?_
  rw [honest.schedule]
  exact hend kind

open Classical in
/-- **`ideal_honest_trace` for the honest prover as a function**, with the lattice prover
`X.prover lat` and the certifier `honestCertifier`: under the hypotheses of
`ideal_complete_explicit` with step circuits that ask nothing of the certificates they are
given, the ideal final verifier accepts the honest claim on every permutation, so for an
adversary of at most `Q` queries that returns that claim and whose trace holds the calls of
recomputing the fresh commitments of the run's trail, the permutations on which the extractor
returns anything but the run's own witnesses are at most `idealError` at
`Q + idealCalls rt bound` queries times the number of permutations. -/
theorem ideal_honest_explicit
    {D : (Block (ZMod q) rt cp → Block (ZMod q) rt cp) → ∀ k, R.Cert k} (hq : q ≤ 2 ^ 64)
    (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b) (Ch : ChallengeSet (negaNorm q N))
    (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C) (hT : Ch.T * (X.b - 1) ≤ expansion)
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lat : ∀ kind, X.Layout kind)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) fun _ _ => True)
    (hsys : X.Compiles R.steps)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (R.steps kind).step.degree)
    (hnodes : ∀ kind, Function.Injective
      fun j : Fin ((R.steps kind).step.roundDegree + 1) => (j.val : K))
    (hnF : ∀ kind, 2 ^ ν ≤ (R.steps kind).fresh.arity ^ (R.steps kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (R.steps kind).acc.arity ^ (R.steps kind).accHeight)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hcapq : X.cap < q) (hread : ∀ kind, R.StepReadsWith kind (fun C => lay C kind) (rd kind))
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfd : ∀ kind, 0 < (R.steps kind).fresh.digest)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    {dist : ℕ} (hdist : HasDist (C₀.words : Set (Fin (2 ^ ν) → ZMod q)) dist)
    (hrad : ∀ kind, (R.steps kind).step.radius < dist)
    (ω : X.shape.Witness) (ωs : List X.shape.Witness)
    (valid : R.ScheduledRun base z0 (ω :: ωs)) (short : (ω :: ωs).length < q)
    (hend : ∀ kind, (afterFolds X.cap ((ω :: ωs).length - 1)).depths.get kind +
      (if kind = (afterFolds X.cap ((ω :: ωs).length - 1)).previous then 1 else 0) ≤ 1)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ)
    (hbound : ∀ kind, refreshCount X.cap kind ((ω :: ωs).length - 1) ≤ bound kind)
    (hclaim : ∀ σ : Perm (Block (ZMod q) rt cp),
      A.run (answer σ) = ⟨(ω :: ωs).length, z0, (ω :: ωs).foldl R.scheme.step z0,
        R.proveIdealWith (X.prover lat) (R.honestCertifier σ C₀) lay (D σ) σ z0 (ω :: ωs)⟩)
    (hwarm : ∀ σ : Perm (Block (ZMod q) rt cp),
      ∀ p ∈ R.trailWith (X.prover lat) (R.honestCertifier σ C₀) lay (D σ) σ z0 1
        (R.firstWith (X.prover lat) lay (D σ) z0 ω) ωs,
      ∀ kind, ∀ c ∈ ((R.steps kind).fresh.commitM (R.steps kind).freshHeight
        (C₀.encodeRows (family _ ((R.tailSet p kind).map Prod.snd) 0))).trace σ,
        ((Sum.inl c.1, c.2) : PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) ∈
          A.trace (answer σ)) :
    (∀ σ : Perm (Block (ZMod q) rt cp), R.IdealAccepts σ bound (A.run (answer σ))) ∧
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.idealExtractionOf rd C₀ ec ((logGame A (idealClaimCheckM bound)).trace (answer σ))
          (A.run (answer σ)) ≠ .history (ω :: ωs)} : ℝ) ≤
      idealError R.steps rt roots err bound (Q + idealCalls R.steps rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have hacc : ∀ σ : Perm (Block (ZMod q) rt cp), R.IdealAccepts σ bound (A.run (answer σ)) :=
    fun σ => by
      rw [hclaim σ]
      exact R.ideal_complete_explicit hq h5 hM hb Ch hC hT hcap fits lat lay (D σ)
        (fun _ _ => True) hlay (fun _ _ _ => trivial) (fun _ => trivial) hsys C₀ hcode hdeg
        hnodes hnF hnA hwidth z0 (ω :: ωs) valid short bound hbound
  exact ⟨hacc, R.ideal_honest_trace (G := fun O => R.honestCertifier O C₀) hb hsys
    (fun σ => R.honestCertifier_correct hcode (fun kind => by rw [hsys kind]; exact hdeg kind)
      hnodes hnF hnA)
    hwidth hlay (folds_correct X hq h5 hM hb Ch hC hT hcap fits lat) hcapq hread hstep hfl hfn
    hal han hfd hfr had har hr hw hmid hnF hdist hrad ω ωs valid short hend hA bound hclaim
    hwarm hacc⟩

end Extract

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
