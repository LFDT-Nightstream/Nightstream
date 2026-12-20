import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# The Poseidon2 circuit, the setup and the golden vector

DR-009 (`paper/decisions/DR-009-field-circuits-golden-vector.md`, items 3 to 5), DR-010 (item 1),
DR-011 (`paper/decisions/DR-011-setup-key-derivation.md`) and DR-014
(`paper/decisions/DR-014-public-state-linked-runs.md`, decision 9, and item 6 of "What Lean proves
before Rust uses it"). Each `def … : Prop` states one claim and the `theorem` after it proves it.

* `Poseidon2CCS`: for every Poseidon2 instance with `α > 0` and a state of width `w`,
  `Implementation.CCS.Computation.Poseidon2`'s circuit holds exactly when every S-box column is the `α`-th power of its
  input form and every output column is its output form. For `4 ∣ w`, an assignment with the
  constant `1` that satisfies it has output state (`outOf`) equal to `permute` of its input state
  (`inOf`), and the honest assignment of any input state satisfies it, holds that state and
  outputs its permutation.
* `Poseidon2CircuitV1`: at the golden vector's sizes (DR-008's instance, state width 16,
  `M = n = 256`) the circuit has 150 S-boxes, its cells lie on its first 166 rows, the honest
  assignment has 183 columns, and the same holds with every size condition discharged.
* `Poseidon2PositionRounds`: the golden circuit has degree `7`, so at `b = 2` its position rounds
  send `max(2b, 8) = 8` elements of `E`.
* `KeyFromSeed`: DR-011's key elements are SHAKE128's 8-byte output words below `q`, one per
  coefficient, and each value below `q` is exactly one kept word below `2^64`.
* `PPBindsSetup`: DR-011's encoding of a CCS, its state width included (DR-014, decision 5), is
  injective across shapes, and two seeded setups of any shapes with the same `pgl/pp` are the same
  seed, `κ`, `m`, shape and CCS, or DR-008's sponge maps two different inputs to the same digest.
  The golden vector's run takes `pgl/pp` from DR-014's decider key, which derives it from the seed
  and the CCS (`DeciderKey.pp`).

The `#guard` lines check that the golden circuit's cells reach row 165 and column 182 and no
further, and two key elements of the golden vector's seed against Python's `hashlib.shake_128`.
They are tests, not proofs.
-/

namespace ProtogaLattice.Tests.ExecGolden

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.Params
  ProtogaLattice.Exec Poseidon2

/-- Poseidon2 as a CCS over `ℤ_q` on a state of width `w`, for any instance with `α > 0` and any
sizes that fit. -/
def Poseidon2CCS : Prop :=
  ∀ (q : ℕ) [NeZero q] (P : Poseidon2.Params) (w n M : ℕ), 0 < P.alpha →
    (symRun (q := q) P w M).inputs.length + w ≤ n →
    (∀ z : Fin M → Fin q, (circuit P w n M).satC z = true ↔
      (∀ j, j < (symRun (q := q) P w M).inputs.length →
        zAt z (1 + w + w + j) = (((symRun (q := q) P w M).inputs.getD j 0).eval z) ^ P.alpha) ∧
      ∀ i, i < w → zAt z (1 + w + i) = ((symRun (q := q) P w M).forms.getD i 0).eval z) ∧
    (4 ∣ w → ∀ z : Fin M → Fin q, zAt z 0 = 1 → (circuit P w n M).satC z = true →
      List.ofFn ((circuit P w n M).outOf z) = permute P (List.ofFn ((circuit P w n M).inOf z))) ∧
    (4 ∣ w → 1 + w + w + (symRun (q := q) P w M).inputs.length ≤ M →
      ∀ x : List (Fin q), x.length = w →
        (circuit P w n M).satC (honest P M x) = true ∧
          List.ofFn ((circuit P w n M).inOf (honest P M x)) = x ∧
          List.ofFn ((circuit P w n M).outOf (honest P M x)) = permute P x)

theorem poseidon2CCS : Poseidon2CCS := by
  intro q _ P w n M hα hn
  exact ⟨fun z => satC_circuit_iff P w z hα hn, fun h4 _ hz h => circuit_sound hα h4 hn hz h,
    fun h4 hM _ hx => circuit_complete hα hx h4 hn hM⟩

/-- DR-014's golden circuit, DR-008's instance on a state of width 16 with `M = n = 256`, has 150
S-boxes, its cells on its first 166 rows and an honest assignment of 183 columns; an assignment with
`z_0 = 1` that satisfies it has output state `permute` of its input state; and the honest
assignment of any 16 elements satisfies it, holds them as its input state, and holds their
permutation as its output state. -/
def Poseidon2CircuitV1 : Prop :=
  ∀ (q : ℕ) [NeZero q],
    (circuit (q := q) Poseidon2.v1 16 256 256).w = 16 ∧
    (symRun (q := q) Poseidon2.v1 16 256).inputs.length = 150 ∧
    (∀ l, ∀ c ∈ (circuit (q := q) Poseidon2.v1 16 256 256).mats l, c.row.val < 166) ∧
    (∀ x : List (Fin q), x.length = 16 → (honestList Poseidon2.v1 x).length = 183) ∧
    (∀ z : Fin 256 → Fin q, z 0 = 1 → (circuit Poseidon2.v1 16 256 256).satC z = true →
      List.ofFn ((circuit Poseidon2.v1 16 256 256).outOf z) =
        permute Poseidon2.v1 (List.ofFn ((circuit Poseidon2.v1 16 256 256).inOf z))) ∧
    ∀ x : List (Fin q), x.length = 16 →
      (circuit Poseidon2.v1 16 256 256).satC (honest Poseidon2.v1 256 x) = true ∧
        List.ofFn ((circuit Poseidon2.v1 16 256 256).inOf (honest Poseidon2.v1 256 x)) = x ∧
        List.ofFn ((circuit Poseidon2.v1 16 256 256).outOf (honest Poseidon2.v1 256 x)) =
          permute Poseidon2.v1 x

theorem poseidon2CircuitV1 : Poseidon2CircuitV1 := by
  intro q _
  have hα : 0 < Poseidon2.v1.alpha := by decide
  have h4 : 4 ∣ 16 := by decide
  have hlen : (symRun (q := q) Poseidon2.v1 16 256).inputs.length = 150 := by
    rw [symRun, (length_symAt Poseidon2.v1 h4 _).2, sboxCount_v1]
  refine ⟨rfl, hlen, fun l c hc => ?_, fun x hx => ?_, fun z hz h => ?_, fun x hx => ?_⟩
  · have := row_lt_of_mem_circuit Poseidon2.v1 16 hc
    omega
  · rw [length_honestList Poseidon2.v1 (by rw [hx]; decide), hx, sboxCount_v1]
  · have hz' : zAt z 0 = 1 := by simpa [zAt] using hz
    exact circuit_sound hα h4 (by omega) hz' h
  · exact circuit_complete hα hx h4 (by omega) (by omega)

/-- DR-014's golden circuit has degree `7`, so at `b = 2` the merged step's position rounds send
`max(2b, deg + 1) = 8` elements of `E`. -/
def Poseidon2PositionRounds : Prop :=
  mergedKh 2 (Poseidon2.circuit (q := v1Modulus) Poseidon2.v1 16 (2 ^ 8) (2 ^ 8)).degree = 8

theorem poseidon2PositionRounds : Poseidon2PositionRounds := by
  unfold Poseidon2PositionRounds
  decide

/-- DR-011's key: coefficient `t < N` of element `(i, j)` of `RqC q N` is the `t`-th of the first
84 little-endian 8-byte words of SHAKE128 of the setup id, the seed, `i` and `j` that is below `q`,
or `0` if fewer than `t + 1` are; and for `q ≤ 2^64` each value below `q` is exactly one kept word,
so a uniform word, kept, is uniform below `q`. -/
def KeyFromSeed : Prop :=
  (∀ (q N : ℕ) [NeZero q] (seed : List UInt8) (i j : ℕ) (t : Fin N),
    (keyElement q N seed i j).coeff t = Fin.ofNat q ((((List.range 84).map fun k => wordValue
      (((shake128 (setupId.toUTF8.toList ++ seed ++ wordBytes 4 i ++ wordBytes 8 j)
        (8 * 84)).drop (8 * k)).take 8)).filter (· < q)).getD t.val 0)) ∧
  ∀ q : ℕ, q ≤ 2 ^ 64 → ∀ a, a < q → Nat.count (fun x => x < q ∧ x % q = a) (2 ^ 64) = 1

theorem keyFromSeed : KeyFromSeed :=
  ⟨fun q N _ seed i j t => coeff_keyElement q N seed i j t, fun _ hq _ ha => count_reject hq ha⟩

/-- DR-011's `pgl/pp` binds the setup. The encoding of a CCS as numbers is injective, across
shapes, and for `q ≥ 2^32`, 32-byte seeds, `κ, m < q` and CCS and layout words below `q`, two
setups with the same digest, of any shapes, are the same seed, `κ`, `m`, shape, CCS and layout
words, or their digest inputs or their layouts' lengths differ and the sponge, under the digests'
tags, maps them to the same digest. The CCS includes its state width, so the same holds for its
public columns (DR-014). -/
def PPBindsSetup : Prop :=
  (∀ (q n M s n' M' s' : ℕ) (C : FqCCS q n M s) (C' : FqCCS q n' M' s'),
    ccsWords C = ccsWords C' → n = n' ∧ M = M' ∧ s = s' ∧ HEq C C') ∧
  ∀ (q : ℕ) [NeZero q] (n M s n' M' s' : ℕ) (S : Duplex.Sponge q) (params : List ℕ)
    (seed seed' : List UInt8) (κ κ' m m' : ℕ) (C : FqCCS q n M s) (C' : FqCCS q n' M' s')
    (layout layout' : List ℕ),
    2 ^ 32 ≤ q → seed.length = 32 → seed'.length = 32 →
    κ < q → κ' < q → m < q → m' < q → (∀ w ∈ ccsWords C, w < q) → (∀ w ∈ ccsWords C', w < q) →
    (∀ w ∈ layout, w < q) → (∀ w ∈ layout', w < q) →
    ppDigest q S params seed κ m C layout = ppDigest q S params seed' κ' m' C' layout' →
    (seed = seed' ∧ κ = κ' ∧ m = m' ∧ n = n' ∧ M = M' ∧ s = s' ∧ HEq C C' ∧ layout = layout') ∨
      (¬ (ppInput seed κ m C layout = ppInput seed' κ' m' C' layout' ∧
          layout.length = layout'.length) ∧
        Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C layout))
            (ppInput seed κ m C layout) 4) =
          Duplex.bytesOfElems (Duplex.hash S
            (Duplex.tag (q := q) ppDomainLabel params (ppPattern C' layout'))
            (ppInput seed' κ' m' C' layout') 4))

theorem ppBindsSetup : PPBindsSetup :=
  ⟨fun _ _ _ _ _ _ _ _ _ h => ccsWords_heq h,
    fun _ _ _ _ _ _ _ _ S params _ _ _ _ _ _ _ _ _ _ hq hs hs' hκ hκ' hm hm' hC hC' hL hL' h =>
      ppDigest_binds hq S params hs hs' hκ hκ' hm hm' hC hC' hL hL' h⟩

-- The golden vector's circuit encodes to words below `q`, as `PPBindsSetup` asks. A compiled
-- check: the kernel does not reduce the circuit's generator (`decide +kernel` gets stuck).
#guard (ccsWords Export.Golden.ccs).all (· < Export.q)

-- The golden circuit's cells reach row 165 and column 182 and no further: 166 rows and 183 columns.
#guard ((List.finRange 2).flatMap fun l => (Export.Golden.ccs.mats l).map (·.row.val)).foldl max 0
  == 165
#guard ((List.finRange 2).flatMap fun l => (Export.Golden.ccs.mats l).map (·.col.val)).foldl max 0
  == 182

/-! ## Known answers -/

-- The golden vector's seed `0, 1, …, 31`: coefficients 0 and 63 of key elements `(0, 0)` and
-- `(14, 511)`, from Python's `hashlib.shake_128`. Coefficient 63 is word 63, from the fourth block.
#guard ((keyElement Export.q 64 Export.Golden.seed 0 0).coeff 0).val == 11678624377338501200
#guard ((keyElement Export.q 64 Export.Golden.seed 0 0).coeff 63).val == 9347954173388160037
#guard ((keyElement Export.q 64 Export.Golden.seed 14 511).coeff 0).val == 5888622752652845674
#guard ((keyElement Export.q 64 Export.Golden.seed 14 511).coeff 63).val == 6261617883119043252

-- Every theorem a golden vector file names exists.
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for n in Export.Golden.allTheorems do
    unless env.contains n.toName do
      throwError m!"golden vector files name {n}, which does not exist"

/-! ## Axiom audit: targets, and every library theorem of the circuit and the setup -/

#audit_axioms ProtogaLattice.Tests.ExecGolden.poseidon2CCS
#audit_axioms ProtogaLattice.Tests.ExecGolden.poseidon2CircuitV1
#audit_axioms ProtogaLattice.Tests.ExecGolden.poseidon2PositionRounds
#audit_axioms ProtogaLattice.Tests.ExecGolden.keyFromSeed
#audit_axioms ProtogaLattice.Tests.ExecGolden.ppBindsSetup
-- Implementation.Transcript.FiatShamir.Seeded
#audit_axioms ProtogaLattice.Exec.decodeMany_flatMap
#audit_axioms ProtogaLattice.Exec.finOf_val
#audit_axioms ProtogaLattice.Exec.decodeMany_idx
#audit_axioms ProtogaLattice.Exec.decTerm_enc
#audit_axioms ProtogaLattice.Exec.decCell_enc
#audit_axioms ProtogaLattice.Exec.decMat_enc
example : (decodeCCS [1, 1, 1, 0, 0] : Option (FqCCS 7 1 1 1)).isSome = true := by rfl
example : (decodeCCS [2, 1, 1, 0, 0] : Option (FqCCS 7 1 1 1)) = none := by rfl
example : (decodeCCS [1, 2, 1, 0, 0] : Option (FqCCS 7 1 1 1)) = none := by rfl
example : (decodeCCS [1, 1, 2, 0, 0] : Option (FqCCS 7 1 1 1)) = none := by rfl

#audit_axioms ProtogaLattice.Exec.decodeCCS_ccsWords
#audit_axioms ProtogaLattice.Exec.ccsWords_injective
#audit_axioms ProtogaLattice.Exec.flatMap_chunks4
#audit_axioms ProtogaLattice.Exec.seedWords_bytes
#audit_axioms ProtogaLattice.Exec.seedWords_injective
#audit_axioms ProtogaLattice.Exec.seedWords_lt
#audit_axioms ProtogaLattice.Exec.map_ofNat_injective
#audit_axioms ProtogaLattice.Exec.ppDigest_eq_hash
#audit_axioms ProtogaLattice.Exec.ppInput_injective
#audit_axioms ProtogaLattice.Exec.ccsWords_heq
#audit_axioms ProtogaLattice.Exec.ppDigest_binds

-- Implementation.CCS.Computation.Poseidon2
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.eval_add
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.eval_const
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.eval_smul
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.eval_unit
#audit_axioms ProtogaLattice.Exec.Poseidon2.Form.eval_zero
#audit_axioms ProtogaLattice.Exec.Poseidon2.blocksG_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.circuit_complete
#audit_axioms ProtogaLattice.Exec.Poseidon2.circuit_sound
#audit_axioms ProtogaLattice.Exec.Poseidon2.circuit_w
#audit_axioms ProtogaLattice.Exec.Poseidon2.eval_lhsForms
#audit_axioms ProtogaLattice.Exec.Poseidon2.externalG_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.externalG_mul
#audit_axioms ProtogaLattice.Exec.Poseidon2.foldl_add_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.foldr_add_acc
#audit_axioms ProtogaLattice.Exec.Poseidon2.getD_append_mid
#audit_axioms ProtogaLattice.Exec.Poseidon2.getD_map_zero
#audit_axioms ProtogaLattice.Exec.Poseidon2.inOf_circuit
#audit_axioms ProtogaLattice.Exec.Poseidon2.internalG_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.internalG_mul
#audit_axioms ProtogaLattice.Exec.Poseidon2.layer_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_externalG
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_honestList
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_internalG
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_iterate_permute
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_layer
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_lhsForms
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_permute
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_sboxIn
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_symAt
#audit_axioms ProtogaLattice.Exec.Poseidon2.length_traceAt
#audit_axioms ProtogaLattice.Exec.Poseidon2.m4G_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.m4G_mul
#audit_axioms ProtogaLattice.Exec.Poseidon2.ofFn_inOf
#audit_axioms ProtogaLattice.Exec.Poseidon2.outOf_circuit
#audit_axioms ProtogaLattice.Exec.Poseidon2.pow_eq
#audit_axioms ProtogaLattice.Exec.Poseidon2.row_lt_of_mem_circuit
#audit_axioms ProtogaLattice.Exec.Poseidon2.row_mem_formRows
#audit_axioms ProtogaLattice.Exec.Poseidon2.row_of_mem_formCells
#audit_axioms ProtogaLattice.Exec.Poseidon2.rowSum_append
#audit_axioms ProtogaLattice.Exec.Poseidon2.rowSum_formCells
#audit_axioms ProtogaLattice.Exec.Poseidon2.rowSum_formRows
#audit_axioms ProtogaLattice.Exec.Poseidon2.rowValC_circuit
#audit_axioms ProtogaLattice.Exec.Poseidon2.satC_circuit_iff
#audit_axioms ProtogaLattice.Exec.Poseidon2.sboxCount_succ
#audit_axioms ProtogaLattice.Exec.Poseidon2.sboxCount_v1
#audit_axioms ProtogaLattice.Exec.Poseidon2.sboxIn_eval
#audit_axioms ProtogaLattice.Exec.Poseidon2.sboxIn_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.sumG_eq
#audit_axioms ProtogaLattice.Exec.Poseidon2.sumG_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.sumsG_map
#audit_axioms ProtogaLattice.Exec.Poseidon2.symAt_inputs_append
#audit_axioms ProtogaLattice.Exec.Poseidon2.symAt_succ
#audit_axioms ProtogaLattice.Exec.Poseidon2.traceAt_snd_append
#audit_axioms ProtogaLattice.Exec.Poseidon2.traceAt_succ
#audit_axioms ProtogaLattice.Exec.Poseidon2.traceRound_fst
#audit_axioms ProtogaLattice.Exec.Poseidon2.traceRun_fst
#audit_axioms ProtogaLattice.Exec.Poseidon2.tracks_of_rows
#audit_axioms ProtogaLattice.Exec.Poseidon2.tracks_of_trace
#audit_axioms ProtogaLattice.Exec.Poseidon2.tracks_succ
#audit_axioms ProtogaLattice.Exec.Poseidon2.tracks_upto
#audit_axioms ProtogaLattice.Exec.Poseidon2.tracks_zero
#audit_axioms ProtogaLattice.Exec.Poseidon2.zAt_honest
-- Foundations.Ring.Rq.Setup
#audit_axioms ProtogaLattice.Exec.coeff_keyElement
#audit_axioms ProtogaLattice.Exec.count_mod_eq
#audit_axioms ProtogaLattice.Exec.count_reject

end ProtogaLattice.Tests.ExecGolden
