import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Clear.FileProducer
import ProtogaLattice.Implementation.Transcript.FiatShamir.Seeded
import ProtogaLattice.Spec.Security.StateHash.Domains

/-! # Collision evidence for a clear file accepted at two distinct setup seeds -/

namespace ProtogaLattice.Exec.IVC.CheckpointSeedBinding
open AdaptiveFoldGame Kind14History LaneCost Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
variable (s : Submission) (z w : Seed)

def input := ppInput (List.ofFn z) 17 (2^19) (s.key z).lane.dk.cs (s.key z).lane.layWords
def tag := Duplex.tag (q := Q) ppDomainLabel Params.v1.words (ppPattern (s.key z).lane.dk.cs (s.key z).lane.layWords)

def prefixDiff (n : ℕ) (x y : List (Fin Q)) : Bool :=
  decide (n ≤ x.length ∧ n ≤ y.length ∧ x.take n ≠ y.take n)

theorem seed_prefix (t : Submission) (ne : z ≠ w) :
    prefixDiff 8 (input s z) (input t w) := by
  apply decide_eq_true
  simp only [input,ppInput,List.append_assoc,List.map_append]
  have size (u : Seed) : ((seedWords (List.ofFn u)).map (Fin.ofNat Q)).length = 8 := by
    simp [seedWords]
  rw [List.take_left' (size z),List.take_left' (size w)]
  simp only [List.length_append,size]
  refine ⟨Nat.le_add_right ..,Nat.le_add_right ..,fun same => ?_⟩
  have raw := map_ofNat_injective (fun x hx => (seedWords_lt _ x hx).trans_le (by decide : 2^32 ≤ Q))
    (fun x hx => (seedWords_lt _ x hx).trans_le (by decide : 2^32 ≤ Q)) same
  exact ne (List.ofFn_injective (seedWords_injective (List.length_ofFn ..) (List.length_ofFn ..) raw))

theorem pp_hash (t : Submission)
    (equal : (s.key z).lane.ppElems = (t.key w).lane.ppElems) :
    Duplex.hash Duplex.v1 (tag s z) (input s z) 4 =
      Duplex.hash Duplex.v1 (tag t w) (input t w) 4 := by
  have h := ((s.key z).lane.bytesOfElems_ppElems).symm.trans
    ((congrArg (fun x => Duplex.bytesOfElems (List.ofFn x)) equal).trans (t.key w).lane.bytesOfElems_ppElems)
  change Duplex.bytesOfElems (Duplex.hash Duplex.v1 (tag s z) (input s z) 4) =
    Duplex.bytesOfElems (Duplex.hash Duplex.v1 (tag t w) (input t w) 4) at h
  have words := congrArg (Duplex.elemsOfBytes (q := Q)) h
  simpa only [Circuit.elemsOfBytes_bytesOfElems (by decide : Q ≤ 2^64)] using words

theorem pp_collision (equal : (s.key z).lane.ppElems = (s.key w).lane.ppElems) :
    Duplex.hash Duplex.v1 (tag s z) (input s z) 4 = Duplex.hash Duplex.v1 (tag s z) (input s w) 4 :=
  pp_hash s z w s equal

def expected (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (p : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness) : HashInput (s.key z).lane.types :=
  ⟨(s.key z).lane.ppElems,c.steps,c.z0,c.zn,p.running⟩

theorem accepted_hash (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (p : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (read : s.read z = some c) (proof : c.proof = some p)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    (s.key z).lane.scheme.out p.fresh = (s.key z).lane.scheme.hash (expected s z c p) ∧ c.steps < Q := by
  have valid := ((eligible s z s.steps.toNat).2 ⟨le_rfl,ok⟩).2
  change clearAccepts s.app (List.ofFn z) ((s.read z).getD _) at valid
  rw [read,Option.getD_some] at valid
  have accepted := ((s.key z).lane.verifyAccepts ..).mp valid
  simp only [Scheme.Accepts,proof] at accepted
  exact ⟨accepted.2.1,lt_of_le_of_lt (ClearVerifierDepth.accepted_steps _ _ _ valid) (by decide)⟩

theorem state_collision (eqn : (s.key z).lane.ppElems ≠ (s.key w).lane.ppElems) (present : s.file.isSome)
    (left : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (right : Kind14Verifier.verifyV1 (s.key w) s.steps s.start s.finish s.file = some ()) :
    ∃ c p, s.read z = some c ∧ c.proof = some p ∧ (spongePair (s.key z).lane (expected s z c p) (expected s w c p)).Wins := by
  obtain ⟨z0,zn,proof,h0,hn,wire,_⟩ := (Kind14Verifier.acceptsV1 ..).mp left
  cases proof with
  | none => cases h : s.file with
    | none => simp [h] at present
    | some bs => rw [h] at wire; exact False.elim wire
  | some p =>
    let c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness := ⟨s.steps.toNat,z0,zn,some p⟩
    have read := (read_iff s z c).2 ⟨rfl,h0,hn,wire⟩
    have other : s.read w = some c := read
    obtain ⟨hz,range⟩ := accepted_hash s z c p read rfl left
    have hw := (accepted_hash s w c p other rfl right).1
    refine ⟨c,p,read,rfl,spongePair_wins (s.key z).lane rfl rfl rfl rfl _ _ range range ?_ (hz.symm.trans hw)⟩
    exact fun same => eqn (congrArg HashInput.key same)

abbrev Evidence := (List (Fin Q) × List (Fin Q)) ⊕ SpongePair

def wins : Evidence → Prop
  | .inl (x,y) => prefixDiff 8 x y ∧ Duplex.hash Duplex.v1 (tag s z) x 4 = Duplex.hash Duplex.v1 (tag s z) y 4
  | .inr pair => pair.AtDomainWidth ∧ pair.Wins

def report : Option Evidence :=
  if (s.key z).lane.ppElems = (s.key w).lane.ppElems then some (.inl (input s z,input s w)) else do
    let c ← s.read z
    let p ← c.proof
    return .inr (spongePair (s.key z).lane (expected s z c p) (expected s w c p))

def reported := ∃ e, report s z w = some e ∧ wins s z e

theorem reports (different : z ≠ w) (present : s.file.isSome)
    (left : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (right : Kind14Verifier.verifyV1 (s.key w) s.steps s.start s.finish s.file = some ()) :
    reported s z w := by
  by_cases equal : (s.key z).lane.ppElems = (s.key w).lane.ppElems
  · exact ⟨.inl (input s z,input s w),ite_eq_left equal,seed_prefix s z w s different,pp_collision s z w equal⟩
  obtain ⟨c,p,read,proof,collision⟩ := state_collision s z w equal present left right
  refine ⟨.inr (spongePair (s.key z).lane (expected s z c p) (expected s w c p)),?_,spongePair_width (List.ofFn z) s.app _ _,collision⟩
  simp only [report,ite_eq_right equal,read,Option.bind_eq_bind,Option.bind_some,proof,Option.pure_def]

open scoped BigOperators Classical in
theorem seed_atom :
    (𝔼 w : Seed, if z = w then (1:ℝ) else 0) = 1 / 2^256 := by
  classical
  rw [Fintype.expect_ite_eq z (fun _ => (1:ℝ))]
  have c : Fintype.card Seed = 2^256 := by
    change Fintype.card (Fin 32 → UInt8) = _
    rw [Fintype.card_fun,Fintype.card_fin]
    have u : Fintype.card UInt8 = 2^8 := by
      simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
        ⟨fun _ _ => UInt8.toFin_inj.mp,fun x => ⟨UInt8.ofFin x,rfl⟩⟩)
    rw [u,←pow_mul]
  rw [c]
  norm_num [NNRat.smul_def]

open scoped BigOperators Classical in
theorem chance (present : s.file.isSome)
    (left : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()) :
    (𝔼 w : Seed, if Kind14Verifier.verifyV1 (s.key w) s.steps s.start s.finish s.file = some () then (1:ℝ) else 0) ≤
      1 / 2^256 + 𝔼 w : Seed, if reported s z w then (1:ℝ) else 0 := by
  classical
  rw [←seed_atom z,←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro w _
  by_cases eqn : z = w
  · rw [ite_eq_left eqn]; split_ifs <;> norm_num
  · rw [ite_eq_right eqn,zero_add]
    by_cases ok : Kind14Verifier.verifyV1 (s.key w) s.steps s.start s.finish s.file = some ()
    · rw [ite_eq_left ok,ite_eq_left (reports s z w eqn present left ok)]
    · rw [ite_eq_right ok]; split <;> norm_num

open scoped Classical in
noncomputable def acceptedScore : ℝ :=
  if Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () then 1 else 0

open scoped BigOperators Classical in
theorem independent (present : s.file.isSome) :
    let p := 𝔼 z : Seed, acceptedScore s z
    p ^ 2 ≤ p * (1 / 2^256) + 𝔼 z : Seed, 𝔼 w : Seed, if reported s z w then (1:ℝ) else 0 := by
  classical
  intro p
  have per (z : Seed) : acceptedScore s z * p ≤
      acceptedScore s z * (1 / 2^256) + 𝔼 w : Seed, if reported s z w then (1:ℝ) else 0 := by
    by_cases ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ()
    · simpa only [acceptedScore,ite_eq_left ok,one_mul,p] using chance s z present ok
    · simp only [acceptedScore,ite_eq_right ok,zero_mul,zero_add]
      exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  have all := Finset.expect_le_expect (s := Finset.univ) fun z _ => per z
  simp only [Finset.expect_add_distrib,←Finset.expect_mul] at all
  exact (sq p).trans_le all

end ProtogaLattice.Exec.IVC.CheckpointSeedBinding
