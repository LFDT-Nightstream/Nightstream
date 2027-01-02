import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotHonestRun
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Complete

/-!
# Completeness of the final verifier of variant L for the honest prover

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set) and
"Variant L". The honest two-slot prover (`LaneTwoSlotIVC.prover`) keeps the assignment of every
step circuit it ran (`honestRun`). For each kind it packs that kind's steps `fresh.width` a
certificate, the last set filled with its last member, accumulates the sets in order from the
dummy accumulator, and names in the log each step's certificate and place
(`CertLog.Honest`, `Spec.IVC.Scheme.TwoSlotHonestLog`).

* `getElem?_filter_take`: the `i`-th element of a list, when it passes a filter, is the element
  of the filtered list at the number of earlier elements that pass.
* `le_mul_certCount`, `pos_of_lt_certCount`, `length_packed`, `getElem?_packed`,
  `mem_of_mem_packed`: `⌈n / width⌉` sets of `width` hold `n` elements, element `p` is in set
  `p / width` at place `p % width`, and every place of every set holds an element of the list.
* `honestFamilies_sat`, `honestEntries_covers`: the packed families of steps that satisfy their
  circuits satisfy the kinds' systems, and every entry is covered by a chain with the families'
  public inputs.
* `exists_honest_log`: steps that satisfy their circuits have an honest log whose chains the
  final verifier's check accepts at every bound that is at least each kind's certificate count.
* `honestRun_getElem?`, `honestRun_length`, `length_kindSteps_honestRun`, `honestRun_complete`,
  `honestRun_linked`, `honestRun_last`: the honest run has one assignment a step, a kind's steps
  number `kindCount`, each assignment satisfies its kind's CCS with `1` in column `0`, each
  step's output state is the next step's input state, and the last step's output state is what
  the final proof's fresh instance carries.
* `certified_complete`: **completeness.** For every valid run of fewer than `q` steps and every
  permutation, the honest prover's claim with an honest log is accepted by the final verifier of
  variant L, at every bound that is at least `certBound`, and each kind's chain has
  `⌈n_kind / fresh.width⌉` certificates.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- `⌈n / width⌉` sets of `width` hold `n` elements. -/
theorem le_mul_certCount {width : ℕ} (hw : 0 < width) (n : ℕ) :
    n ≤ width * certCount width n := by
  unfold certCount
  have h := Nat.div_add_mod (n + width - 1) width
  have hm := Nat.mod_lt (n + width - 1) hw
  omega

/-- A list with a set is not empty. -/
theorem pos_of_lt_certCount {width n c : ℕ} (hw : 0 < width) (h : c < certCount width n) :
    0 < n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [certCount, Nat.zero_add, Nat.div_eq_of_lt (Nat.sub_lt hw Nat.one_pos)] at h
    omega
  · exact hn

variable {α : Type} [Inhabited α]

theorem length_packed (width : ℕ) (l : List α) :
    (packed width l).length = certCount width l.length :=
  List.length_ofFn

/-- Element `p` of a list is in set `p / width` at place `p % width`. -/
theorem getElem?_packed {width : ℕ} (hw : 0 < width) (l : List α) {p : ℕ} (hp : p < l.length) :
    ∃ f, (packed width l)[p / width]? = some f ∧ f ⟨p % width, Nat.mod_lt _ hw⟩ = l[p] := by
  have hc : p / width < certCount width l.length :=
    Nat.div_lt_of_lt_mul (lt_of_lt_of_le hp (le_mul_certCount hw _))
  refine ⟨_, by rw [packed, List.getElem?_ofFn, dite_eq_left hc], ?_⟩
  show l.getD (min (p / width * width + p % width) (l.length - 1)) default = l[p]
  rw [Nat.div_add_mod' p width, min_eq_left (by omega), List.getD_eq_getElem _ _ hp]

/-- Every place of every set holds an element of the list: the filling repeats a member. -/
theorem mem_of_mem_packed {width : ℕ} {l : List α} {f : Fin width → α}
    (hf : f ∈ packed width l) (a : Fin width) : f a ∈ l := by
  obtain ⟨c, rfl⟩ := (List.mem_ofFn' _ _).mp hf
  have hn := pos_of_lt_certCount a.pos c.isLt
  have hi : min (c.val * width + a.val) (l.length - 1) < l.length := by omega
  show l.getD _ default ∈ l
  rw [List.getD_eq_getElem _ _ hi]
  exact List.getElem_mem _

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
open ProtogaLattice.Params.TwoSlot (limit digitRange expansion)

/-- The `i`-th element of a list, when it passes a filter, is the element of the filtered list
at the number of earlier elements that pass. -/
theorem getElem?_filter_take {α : Type} (p : α → Bool) (l : List α) {i : ℕ} {e : α}
    (he : l[i]? = some e) (hp : p e = true) :
    (l.filter p)[((l.take i).filter p).length]? = some e := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp he
  have hsplit : l.filter p = (l.take i).filter p ++ l[i] :: (l.drop (i + 1)).filter p := by
    conv_lhs => rw [← List.take_append_drop i l, List.filter_append, List.drop_eq_getElem_cons hi]
    rw [List.filter_cons_of_pos hp]
  rw [hsplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
  rfl

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K] [Fintype K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))}

omit [DecidableEq K] [Fintype K] in
/-- **The packed families satisfy the systems.** When every step's assignment satisfies its
kind's CCS with `1` in column `0`, every family of every kind, the filled places of the last
one included, satisfies that kind's system. -/
theorem honestFamilies_sat (hsys : X.Compiles Zs)
    (h0 : ∀ e ∈ zs, ∀ j : Fin (2 ^ ℓz), j.val = 0 → e.2 j = 1)
    (hsat : ∀ e ∈ zs, (X.cs e.1).satC e.2 = true) (kind : CircuitKind) :
    ∀ f ∈ X.honestFamilies Zs kind zs, (Zs kind).step.system.FamilySat f.1 f.2 := by
  intro f hf a
  obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
  obtain ⟨e, he, heq⟩ := List.mem_map.mp (mem_of_mem_packed hg a)
  obtain ⟨hmem, hk⟩ := List.mem_filter.mp he
  obtain rfl : e.1 = kind := of_decide_eq_true hk
  rw [hsys e.1]
  show (X.cs e.1).toSystem.Sat (fun j => toZ ((X.cs e.1).pubOf (g a) j)) fun col => toZ (g a col)
  rw [← heq]
  exact ((X.cs e.1).satC_iff_toSystem (h0 e hmem)).mp (hsat e hmem)

omit [DecidableEq K] [Fintype K] in
/-- **Every step is covered.** A log whose chains have one certificate a packed family, with the
family's public inputs, holds every step's public input at the certificate and place that
`honestEntries` names. -/
theorem honestEntries_covers {log : X.CertLog Zs} (hwidth : ∀ kind, 0 < (Zs kind).fresh.width)
    (hxs : ∀ kind, (log.chains kind).certs.map (·.xs) =
      (X.honestFamilies Zs kind zs).map Prod.fst) :
    ∀ e ∈ X.honestEntries Zs zs, log.Covers e := by
  intro e he
  obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp he
  obtain ⟨p, hp⟩ : ∃ p, p = ((zs.take i).filter fun e => decide (e.1 = zs[i].1)).length :=
    ⟨_, rfl⟩
  have hget := getElem?_filter_take (fun e => decide (e.1 = zs[i].1)) zs
    (List.getElem?_eq_getElem i.isLt) (decide_eq_true rfl)
  rw [← hp] at hget
  have hks : (kindSteps zs[i].1 zs)[p]? = some zs[i].2 := by
    rw [kindSteps, List.getElem?_map, hget]
    rfl
  obtain ⟨hlt, hval⟩ := List.getElem?_eq_some_iff.mp hks
  obtain ⟨f, hf, hfa⟩ := getElem?_packed (hwidth zs[i].1) _ hlt
  have hmap := congrArg (fun l => l[p / (Zs zs[i].1).fresh.width]?) (hxs zs[i].1)
  simp only [List.getElem?_map, honestFamilies, hf, Option.map_some] at hmap
  obtain ⟨C, hC, hCxs⟩ := Option.map_eq_some_iff.mp hmap
  subst hp
  refine ⟨C, hC, Nat.mod_lt _ (hwidth _), ?_⟩
  rw [hCxs]
  exact funext fun j => congrArg (fun z => toZ ((X.cs zs[i].1).pubOf z j)) (hfa.trans hval)

/-- **Steps that satisfy their circuits have an honest log.** Let every step's assignment
satisfy its kind's CCS with `1` in column `0`. Then there is a log that is the honest prover's
for those steps, each kind's chain has `⌈n_kind / fresh.width⌉` certificates for the `n_kind`
steps of that kind, every entry is covered, and the check of both chains accepts on `O` at every
bound that is at least both counts. -/
theorem exists_honest_log (hsys : X.Compiles Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (Zs kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (Zs kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight)
    (hwidth : ∀ kind, 0 < (Zs kind).fresh.width)
    (h0 : ∀ e ∈ zs, ∀ j : Fin (2 ^ ℓz), j.val = 0 → e.2 j = 1)
    (hsat : ∀ e ∈ zs, (X.cs e.1).satC e.2 = true) :
    ∃ log : X.CertLog Zs, log.Honest O C₀ zs ∧
      (∀ kind, (log.chains kind).certs.length =
        certCount (Zs kind).fresh.width (kindSteps kind zs).length) ∧
      (∀ e ∈ log.steps, log.Covers e) ∧
      ∀ bound, (∀ kind, certCount (Zs kind).fresh.width (kindSteps kind zs).length ≤ bound) →
        (log.checkM bound).run O = true := by
  have hlen : ∀ kind, (X.honestFamilies Zs kind zs).length =
      certCount (Zs kind).fresh.width (kindSteps kind zs).length := fun kind => by
    rw [honestFamilies, List.length_map, length_packed]
  have hchain : ∀ kind, ∃ L : (Zs kind).CertChain,
      L.start = ⟨treeCommit (ν := ν) (Zs kind).acc O (Zs kind).accHeight (Zs kind).coords 0,
        dummyClaim (Zs kind).step.system⟩ ∧
      L.certs.map (·.xs) = (X.honestFamilies Zs kind zs).map Prod.fst ∧
      L.certs.map (·.freshRoot) = (X.honestFamilies Zs kind zs).map (fun f =>
        freshCommit (Zs kind).fresh O (Zs kind).freshHeight C₀ f.2) ∧
      ∀ bound, (X.honestFamilies Zs kind zs).length ≤ bound → (L.checkM bound).run O = true :=
    fun kind => CertChain.checkM_complete_dummy (O := O) C₀ (hcode kind)
      (by rw [hsys kind]; exact hdeg kind) (hnF kind) (hnA kind) _
      (honestFamilies_sat hsys h0 hsat kind)
  choose chains hstart hxs hroots hrun using hchain
  refine ⟨⟨X.honestEntries Zs zs, chains⟩, ⟨rfl, hstart, hxs, hroots⟩, fun kind => ?_,
    honestEntries_covers hwidth hxs, fun bound hbound => ?_⟩
  · rw [← hlen, ← List.length_map (f := fun C : (Zs kind).Certificate => C.xs), hxs,
      List.length_map]
  · have hl := hrun .light bound (by rw [hlen]; exact hbound _)
    have hr := hrun .refresh bound (by rw [hlen]; exact hbound _)
    simp [CertLog.checkM, hl, hr]

variable [Fact (NonSquare q r)] [NeZero N]

section Run

variable {lay : ∀ kind, X.Layout kind} {z0 : X.shape.State} {ωs : List X.shape.Witness}

/-- Step `j` of the honest run is the kind and the layout's assignment of what the `j`-th
circuit was run on. -/
theorem honestRun_getElem? {j : ℕ} {e : CircuitKind × (Fin (2 ^ ℓz) → Fin q)}
    (he : (X.honestRun lay z0 ωs)[j]? = some e) :
    ∃ w, ((X.prover lay).written X.config z0 ωs)[j]? = some w ∧
      e = (w.kind, (lay w.kind).write w.inp w.out) := by
  rw [honestRun, List.getElem?_map] at he
  obtain ⟨w, hw, rfl⟩ := Option.map_eq_some_iff.mp he
  exact ⟨w, hw, rfl⟩

theorem honestRun_length : (X.honestRun lay z0 ωs).length = ωs.length := by
  rw [honestRun, List.length_map, length_written]

/-- **Each step's output state is the next step's input state**, for circuits that are complete
for their layouts, along a valid run of fewer than `q` steps of a correct prover. -/
theorem honestRun_linked (hlay : ∀ kind, X.StepComplete kind (lay kind)) {βf β : ℕ}
    (correct : (X.prover lay).Correct X.config (limit X.K) (X.opens βf β lay) ωs.length)
    (valid : X.scheme.ValidRun z0 ωs) (short : ωs.length < q) (j : ℕ)
    (e e' : CircuitKind × (Fin (2 ^ ℓz) → Fin q)) (he : (X.honestRun lay z0 ωs)[j]? = some e)
    (he' : (X.honestRun lay z0 ωs)[j + 1]? = some e') :
    outState ((X.cs e.1).pubOf e.2) = inState ((X.cs e'.1).pubOf e'.2) := by
  obtain ⟨w, hw, rfl⟩ := honestRun_getElem? he
  obtain ⟨w', hw', rfl⟩ := honestRun_getElem? he'
  have hj : j + 1 < ωs.length := by
    have := (List.getElem?_eq_some_iff.mp hw').1
    rwa [length_written] at this
  obtain ⟨ht, hi, hserve, -⟩ := written_served X.config (X.prover lay) correct ωs valid (Nat.le_refl _) j w hw
  obtain ⟨ht', hi', hserve', -⟩ :=
    written_served X.config (X.prover lay) correct ωs valid (Nat.le_refl _) (j + 1) w' hw'
  obtain ⟨-, -, hout, -, -⟩ := hlay w.kind w.inp w.out ht (by omega) hserve
  obtain ⟨-, -, -, hin, -⟩ := hlay w'.kind w'.inp w'.out ht' (by omega) hserve'
  have hlink := written_linked X.config (X.prover lay) z0 ωs j w w' hw hw'
  have hhash : X.config.hash = X.stateHash := by simp only [config, configWithEquality]
  rw [hhash] at hlink
  exact (hout.trans hlink).trans hin.symm

/-- **Each step's assignment satisfies its kind's CCS with `1` in column `0`**, for circuits
that are complete for their layouts, along a valid run of fewer than `q` steps of a correct
prover. -/
theorem honestRun_complete (hlay : ∀ kind, X.StepComplete kind (lay kind)) {βf β : ℕ}
    (correct : (X.prover lay).Correct X.config (limit X.K) (X.opens βf β lay) ωs.length)
    (valid : X.scheme.ValidRun z0 ωs) (short : ωs.length < q) :
    ∀ e ∈ X.honestRun lay z0 ωs, (∀ j : Fin (2 ^ ℓz), j.val = 0 → e.2 j = 1) ∧
      (X.cs e.1).satC e.2 = true := by
  intro e he
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp he
  obtain ⟨w, hw, heq⟩ := honestRun_getElem? (List.getElem?_eq_getElem hj)
  rw [honestRun_length] at hj
  obtain ⟨ht, hi, hserve, -⟩ := written_served X.config (X.prover lay) correct ωs valid (Nat.le_refl _) j w hw
  obtain ⟨h0, hsat, -⟩ := hlay w.kind w.inp w.out ht (by omega) hserve
  rw [heq]
  exact ⟨h0, hsat⟩

/-- **A kind's steps of the honest run number `kindCount`**: the steps whose circuit the
schedule selects with that kind, the base step counted as light. -/
theorem length_kindSteps_honestRun {βf β : ℕ}
    (correct : (X.prover lay).Correct X.config (limit X.K) (X.opens βf β lay) ωs.length)
    (valid : X.scheme.ValidRun z0 ωs) (kind : CircuitKind) :
    (kindSteps kind (X.honestRun lay z0 ωs)).length = kindCount X.cap kind ωs.length := by
  rw [kindSteps, List.length_map, ← List.countP_eq_length_filter, honestRun, List.countP_map]
  exact countP_kind_written X.config (X.prover lay) correct ωs valid (Nat.le_refl _) kind

/-- **The last step's output state is what the final proof's fresh instance carries.** -/
theorem honestRun_last {p : FinalProof X.types (Slots X.shape.AccWitness)}
    (hp : (X.prover lay).prove X.config z0 ωs = some p)
    {e : CircuitKind × (Fin (2 ^ ℓz) → Fin q)}
    (he : (X.honestRun lay z0 ωs)[ωs.length - 1]? = some e) :
    outState ((X.cs e.1).pubOf e.2) = X.scheme.out p.fresh := by
  obtain ⟨w, hw, rfl⟩ := honestRun_getElem? he
  rw [← length_written X.config (X.prover lay) z0 ωs, ← List.getLast?_eq_getElem?] at hw
  rw [prove_fresh X.config (X.prover lay) z0 ωs hp hw]
  rfl

end Run

/-- **Completeness of the final verifier of variant L.** Take the hypotheses of the two-slot
IVC's completeness (`LaneTwoSlotIVC.complete`), compiled steps on the kinds' systems whose codes
extend one base code `C₀`, trees of at least `2^ν` leaves, a positive width, and each kind's
system of degree at most its compiled step's. For every valid run of fewer than `q` steps from
`z_0` on the witnesses `ωs` and every function `O` on the sponge's states, there is a log that
is the honest prover's for the run's steps on `O`: each kind's steps packed `fresh.width` a
certificate in the run's order, the last set filled with its last member. Each kind's chain has
`⌈n_kind / fresh.width⌉` certificates, with `n_kind = kindCount cap kind n` the number of the
`n` steps whose circuit has that kind. The final verifier of variant L accepts the honest
prover's claim with that log on `O` at every bound that is at least `certBound`, the larger of
the two counts. -/
theorem certified_complete (hq : q ≤ 2 ^ 64) (h5 : 5 ≤ q) (hM : N ≤ M) (hb : 2 ≤ X.b)
    (Ch : ChallengeSet (negaNorm q N)) (hC : ∀ x ∈ negaChallenges q N 2, x ∈ Ch.C)
    (hT : Ch.T * (X.b - 1) ≤ expansion) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (lay : ∀ kind, X.Layout kind)
    (hlay : ∀ kind, X.StepComplete kind (lay kind)) (hsys : X.Compiles Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (Zs kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (X.cs kind).toSystem.degree ≤ (Zs kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight)
    (hwidth : ∀ kind, 0 < (Zs kind).fresh.width)
    (z0 : X.shape.State) (ωs : List X.shape.Witness) (valid : X.scheme.ValidRun z0 ωs)
    (short : ωs.length < q) :
    ∃ log : X.CertLog Zs, log.Honest O C₀ (X.honestRun lay z0 ωs) ∧
      (∀ kind, (log.chains kind).certs.length =
        certCount (Zs kind).fresh.width (kindCount X.cap kind ωs.length)) ∧
      ∀ bound, X.certBound Zs ωs.length ≤ bound →
        X.CertAccepts Zs O bound ⟨ωs.length, z0, ωs.foldl X.scheme.step z0,
          ((X.prover lay).prove X.config z0 ωs).map fun p =>
            ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩ := by
  have correct := X.correct hq h5 hM hb Ch hC hT hcap fits 0 lay hlay short
  have hacc := X.complete hq h5 hM hb Ch hC hT hcap fits lay hlay short z0 ωs valid le_rfl
  have hrun := honestRun_complete hlay correct valid short
  obtain ⟨log, honest, hcount, hcov, hcheck⟩ := exists_honest_log (O := O) hsys C₀ hcode hdeg
    hnF hnA hwidth (fun e he => (hrun e he).1) (fun e he => (hrun e he).2)
  simp only [length_kindSteps_honestRun correct valid] at hcount hcheck
  refine ⟨log, honest, hcount, fun bound hbound => ⟨?_, ?_, ?_, short⟩⟩
  · cases proof : (X.prover lay).prove X.config z0 ωs with
    | none =>
      simp only [IVC.Scheme.Accepts, proof] at hacc
      simpa only [IVC.Scheme.Accepts, Option.map_none] using hacc
    | some p =>
      simp only [IVC.Scheme.Accepts, proof] at hacc
      simpa only [IVC.Scheme.Accepts, Option.map_some] using hacc
  · have hboth := hcheck bound fun kind => by
      cases kind
      · exact (le_max_left _ _).trans hbound
      · exact (le_max_right _ _).trans hbound
    cases proof : (X.prover lay).prove X.config z0 ωs with
    | none => simp [claimCheckM]
    | some p => simpa [claimCheckM] using hboth
  · intro p' proof'
    cases proof : (X.prover lay).prove X.config z0 ωs with
    | none => simp [proof] at proof'
    | some p =>
      simp only [proof, Option.map_some, Option.some.injEq] at proof'
      subst proof'
      have hentry : ∀ (j : ℕ) (e : X.StepEntry), log.steps[j]? = some e →
          ∃ e₀, (X.honestRun lay z0 ωs)[j]? = some e₀ ∧ e.pub = (X.cs e₀.1).pubOf e₀.2 :=
        fun j e he => by
          rw [honest.steps] at he
          obtain ⟨h, rfl⟩ := List.getElem?_eq_some_iff.mp he
          rw [honestEntries, List.length_ofFn] at h
          exact ⟨_, List.getElem?_eq_getElem h, by simp [honestEntries]⟩
      refine ⟨by rw [honest.steps, honestEntries, List.length_ofFn, honestRun_length],
        fun e he => ?_, fun j e e' he he' => ?_, hcov⟩
      · obtain ⟨e₀, he₀, hpub⟩ := hentry _ e he
        rw [hpub]
        exact honestRun_last proof he₀
      · obtain ⟨e₀, he₀, hpub⟩ := hentry _ e he
        obtain ⟨e₁, he₁, hpub'⟩ := hentry _ e' he'
        rw [hpub, hpub']
        exact honestRun_linked hlay correct valid short j e₀ e₁ he₀ he₁

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
