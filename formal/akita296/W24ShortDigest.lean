import W24ShortVerifier

/-! Terminal hash locality for W24, adapted from SuperNeo #296 Replay.DigestFree,
`68b0b0d` (Apache-2.0), Akita Lemma 10.47. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Terminal
open Raw.Input (messages fullSetup)
open ProtogaLattice.Exec hiding Op

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Bytes.array

noncomputable section

local instance : Algebra Zq W24Link.PrefixLaw.K :=
  inferInstanceAs (Algebra (ZMod Memory.fieldModulus) W24Link.PrefixLaw.K)
local instance : Degree2 W24Link.PrefixLaw.K := challengeDegreeTwo

private theorem free :
    let sk := skeleton (layout24 0 0)
    (sk.take (sk.length - 1)).all (fun op => !op.isTerminal) = true := by
  decide +kernel

private theorem prefix_free {ops : Array Op} {plan : Array Replay.Run} {zMax rice : ℕ}
    (scripted : script (layout24 zMax rice) plan = .ok ops) :
    ∀ x ∈ ops.zipIdx.toList.take (ops.size - 1), x.1.isTerminal = false := by
  have erased : ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase scripted]
    rfl
  intro x member
  obtain ⟨j, inside, at_⟩ := List.getElem_of_mem member
  have short : j < ops.size - 1 ∧ j < ops.zipIdx.toList.length := by
    rw [List.length_take] at inside
    omega
  rw [List.getElem_take, zipIdx_getElem ops short.2] at at_
  subst x
  cases found : ops[j]'(by simpa using short.2) with
  | terminal level =>
    let sk := skeleton (layout24 0 0)
    have size : ops.size = sk.length := size_skeleton erased
    have got : (sk.take (sk.length - 1))[j]? = some (.terminal level) := by
      rw [List.getElem?_take_of_lt (by omega), ← show ops.toList.map Op.erase = sk from erased,
        List.getElem?_map, Array.getElem?_toList, Array.getElem?_eq_getElem (by omega), found]
      rfl
    exact (Bool.false_ne_true (List.all_eq_true.mp free _ (List.mem_of_getElem? got))).elim
  | _ => rfl

private theorem replay_digest {p : Public} {zMax rice : ℕ} {proof : ByteArray} {ms : Array Replay.Message}
    (layout : p.layout = layout24 zMax rice) (scripted : script p.layout p.plan = .ok p.ops)
    (ran : (replay p p.ops proof ms).1 = none) (f : ByteArray → ByteArray)
    (same : ∀ blocks, blocksIn p (before p proof ms) 6 = some blocks →
      p.digest (eBytes terminal blocks.1) = f (eBytes terminal blocks.1) ∧
      p.digest (tBytes terminal blocks.2) = f (tBytes terminal blocks.2)) :
    (replay (p.withDigest f) p.ops proof ms).1 = none := by
  have script' : script (layout24 zMax rice) p.plan = .ok p.ops := layout ▸ scripted
  have lastOp := (script24 script').2.1
  have part := take_succ_zipIdx _ lastOp
  rw [List.take_of_length_le (by simp only [Array.length_toList, Array.size_zipIdx]; omega)] at part
  have eq := step_digest_congr p proof ms p.digest f (p.ops.size - 1) (.terminal 6)
    (before p proof ms) (by
      intro level matchLevel
      have id : (6 : ℕ) = level := Option.some.inj matchLevel
      subst level
      rw [layout]
      exact same)
  rw [Public.withDigest_self] at eq
  rw [replay_none_iff, part, runFrom_append_fst, runFrom_cons_fst] at ran ⊢
  rw [show channelStart (p.withDigest f) = channelStart p from rfl]
  rw [runFrom_withDigest _ _ _ _ _ _ (prefix_free script')]
  exact ⟨ran.1, (congrArg Prod.fst eq).symm.trans ran.2.1, rfl⟩

def terminalInputs (p : Public) (proof : ByteArray) :=
  inputs p.sealed (before p.sealed proof (messages p.sealed proof)) (fullSetup p.sealed)

private theorem terminalInputs_withDigest {p : Public} {zMax rice : ℕ}
    (layout : p.layout = layout24 zMax rice) (proof : ByteArray) (f : ByteArray → ByteArray) :
    terminalInputs (p.withDigest f) proof = terminalInputs p proof := by
  have ly : p.sealed.layout = layout24 zMax rice := layout
  rw [terminalInputs, Public.withDigest_sealed, messages_withDigest, before_withDigest ly]
  rfl

private theorem transfer {p : Public} {zMax rice : ℕ} (layout : p.layout = layout24 zMax rice)
    (proof : ByteArray) (f : ByteArray → ByteArray)
    (agree : ∀ b : Last, terminalInputs p proof = (b.e, fun i : Fin terminal.innerRank => b.t i) →
      p.digest (eInput b.e) = f (eInput b.e) ∧ p.digest (tInput terminal b.t) = f (tInput terminal b.t))
    (accepted : verifyProof p proof = .verdict .accept) :
    verifyProof (p.withDigest f) proof = .verdict .accept := by
  obtain ⟨shape, run⟩ := (verifyProof_accept_iff p proof).mp accepted
  have script₀ := verifyProof_scripted run
  obtain ⟨ms, full, z, b, n, h⟩ := ofReplay W24Link.PrefixLaw.K p proof layout accepted
  have eq : terminalInputs p proof = (b.e, fun i : Fin terminal.innerRank => b.t i) := by
    rw [terminalInputs, messages, h.checkpoints.decoded, fullSetup, h.checkpoints.terminalSetup]
    exact inputs_eq h.record.reconstructed
  have answers := agree b eq
  have ly : p.sealed.layout = layout24 zMax rice := layout
  have replayed : (replay (p.sealed.withDigest f) p.sealed.ops proof ms).1 = none := by
    apply replay_digest ly script₀ h.checkpoints.replayed
    intro blocks got
    obtain ⟨e, t, recovered, he, ht⟩ := h.record.reconstructed
    have same : blocksIn p.sealed (before p.sealed proof ms) 6 = some (e, t) := by
      rw [blocksIn, h.checkpoints.terminalSetup, Option.bind_some]
      have sh : p.sealed.layout.terminal.shape = terminal := by rw [ly]; rfl
      rw [sh]
      exact recovered
    have id := Option.some.inj (got.symm.trans same)
    rw [id]
    dsimp only
    rw [← he, ← ht]
    exact answers
  refine (verifyProof_accept_iff _ _).mpr ⟨shape, ?_⟩
  rw [Public.withDigest_sealed, verifyProof_script (p.sealed.withDigest f) proof (ops := p.sealed.ops) script₀,
    verifyBytes, h.checkpoints.decoded]
  simp only [verdict, replayed, verdictOf, ite_true]

theorem terminal_congr {p : Public} {zMax rice : ℕ} (layout : p.layout = layout24 zMax rice)
    (proof : ByteArray) (f : ByteArray → ByteArray)
    (agree : ∀ b : Last, terminalInputs p proof = (b.e, fun i : Fin terminal.innerRank => b.t i) →
      p.digest (eInput b.e) = f (eInput b.e) ∧ p.digest (tInput terminal b.t) = f (tInput terminal b.t)) :
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest f) proof = .verdict .accept := by
  refine ⟨transfer layout proof f agree, transfer (p := p.withDigest f) layout proof p.digest ?_⟩
  intro b seen
  rw [terminalInputs_withDigest layout] at seen
  exact ⟨(agree b seen).1.symm, (agree b seen).2.symm⟩

variable {Id : Type} {cfg : Protocol Id} (v : Result cfg)

private theorem reading_inputs :
    v.reading.blocks = terminalInputs
      (v.packet.publicFor v.reading.draws v.reading.opening) v.packet.proof := by
  let p := v.packet.publicFor v.reading.draws v.reading.opening
  let plan := cfg.schedule v.packet.entry
  have ly : p.layout = layout24 plan.zMax plan.rice := rfl
  exact terminalInputs_withDigest ly v.packet.proof cfg.digest

theorem verify_digest_iff (hash : Hash) (h : v.queried hash) :
    let p := v.packet.publicFor v.reading.draws v.reading.opening
    let proof := v.packet.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest (digest hash)) proof = .verdict .accept := by
  intro p proof
  let plan := cfg.schedule v.packet.entry
  have ly : p.layout = layout24 plan.zMax plan.rice := rfl
  apply terminal_congr ly
  intro b eq
  unfold Result.queried at h
  rw [reading_inputs, eq] at h
  change v.replies _ = _ ∧ v.replies _ = _
  rw [digest_e, digest_t, Result.replies, Result.replies, size_eInput, size_tInput,
    ite_eq_left (by decide), ite_eq_right (by decide), h.1, h.2]
  exact ⟨rfl, rfl⟩

def encodeInput : Input → ByteArray
  | .inl e => eInput e
  | .inr t => tInput terminal (fun i => if h : i < terminal.innerRank then t ⟨i, h⟩ else 0)

private theorem fold_eq {A B : Type} (xs : List B) (x : A) (f g : A → B → A)
    (agree : ∀ y i, i ∈ xs → f y i = g y i) : xs.foldl f x = xs.foldl g x := by
  induction xs generalizing x with
  | nil => rfl
  | cons i rest ih =>
    rw [List.foldl_cons, List.foldl_cons, agree x i List.mem_cons_self]
    exact ih _ fun y j hj => agree y j (List.mem_cons_of_mem i hj)

theorem encode_t (t : ℕ → Atom) :
    encodeInput (.inr (fun i : Fin terminal.innerRank => t i.val)) = tInput terminal t := by
  unfold encodeInput tInput
  apply congrArg digestInput
  apply fold_eq
  intro x i hi
  simp only [dite_eq_left (List.mem_range.mp hi)]

def byteHash (f : ByteArray → DigestValue) : Hash := fun x => f (encodeInput x)

theorem verify_bytes_iff (f : ByteArray → DigestValue) (h : v.queried (byteHash f)) :
    let p := v.packet.publicFor v.reading.draws v.reading.opening
    let proof := v.packet.proof
    verifyProof p proof = .verdict .accept ↔
      verifyProof (p.withDigest (fun x => Bytes.array (f x))) proof = .verdict .accept := by
  intro p proof
  refine (verify_digest_iff v _ h).trans ?_
  let plan := cfg.schedule v.packet.entry
  have ly : (p.withDigest (digest (byteHash f))).layout = layout24 plan.zMax plan.rice := rfl
  refine terminal_congr ly proof (fun x => Bytes.array (f x)) ?_
  intro b _
  rw [Public.withDigest_digest, digest_e, digest_t]
  exact ⟨rfl, congrArg (fun x => Bytes.array (f x)) (encode_t b.t)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.terminal_congr
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_digest_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.encode_t
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_bytes_iff

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
