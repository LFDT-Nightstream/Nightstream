import ProtogaLattice.Spec.Security.Oracle.Keys.IdealKeyDistribution
import ProtogaLattice.Proofs.Transcript.Encoding.Spec
import Mathlib.Logic.Equiv.Set

/-!
# DR-011 queries to one ideal SHAKE oracle
-/

namespace ProtogaLattice.Exec.IdealDR011

abbrev SetupSeed := Fin 32 → UInt8

def query (seed : SetupSeed) (e : Entry) :=
  keyInput (List.ofFn seed) e.1.val e.2.val

theorem query_injective : Function.Injective (fun p : SetupSeed × Entry => query p.1 p.2) := by
  rintro ⟨a,i,j⟩ ⟨b,k,l⟩ same
  change keyInput _ _ _ = keyInput _ _ _ at same
  simp only [keyInput,List.append_assoc] at same
  obtain ⟨seeds,indices⟩ := List.append_inj (List.append_cancel_left same) (by simp only [List.length_ofFn])
  obtain ⟨rows,cols⟩ := List.append_inj indices (by simp only [length_wordBytes])
  have decode {n w : ℕ} (fits : n ≤ 256^w) (x : Fin n) :
      wordValue (wordBytes w x.val) = x.val := by
    rw [wordValue_wordBytes,Nat.mod_eq_of_lt (x.isLt.trans_le fits)]
  have r := congrArg wordValue rows
  have c := congrArg wordValue cols
  rw [decode (by decide : 17 ≤ 256^4),decode (by decide : 17 ≤ 256^4)] at r
  rw [decode (by decide : 2^19 ≤ 256^8),decode (by decide : 2^19 ≤ 256^8)] at c
  exact Prod.ext (List.ofFn_injective seeds) (Prod.ext (Fin.ext r) (Fin.ext c))

/-- All fixed-width inputs, including strings outside the DR-011 domain. -/
abbrev OracleInput := Fin (setupId.toUTF8.toList.length + 32 + 4 + 8) → UInt8

theorem query_length (seed : SetupSeed) (e : Entry) :
    (query seed e).length = setupId.toUTF8.toList.length + 32 + 4 + 8 := by
  simp only [query,keyInput,List.length_append,List.length_ofFn,length_wordBytes]

def oracleInput (seed : SetupSeed) (e : Entry) : OracleInput :=
  fun i => (query seed e).get (i.cast (query_length seed e).symm)

theorem oracleInput_bytes (seed : SetupSeed) (e : Entry) :
    List.ofFn (oracleInput seed e) = query seed e := by
  apply List.ext_getElem
  · rw [List.length_ofFn,query_length]
  · intros
    simp only [List.getElem_ofFn,oracleInput,List.get_eq_getElem,Fin.val_cast]

theorem oracleInput_joint_injective :
    Function.Injective (fun p : SetupSeed × Entry => oracleInput p.1 p.2) := by
  rintro ⟨a,i⟩ ⟨b,j⟩ h
  have same := congrArg List.ofFn h
  change List.ofFn (oracleInput a i) = List.ofFn (oracleInput b j) at same
  rw [oracleInput_bytes,oracleInput_bytes] at same
  exact query_injective (a₁ := (a,i)) (a₂ := (b,j)) same

theorem oracleInput_injective (seed : SetupSeed) : Function.Injective (oracleInput seed) := by
  intro a b h
  exact congrArg Prod.snd (oracleInput_joint_injective (a₁ := (seed,a)) (a₂ := (seed,b)) h)

theorem restriction_mass {I K V : Type} [Fintype I] [Fintype K] [Fintype V] [Nonempty V]
    [DecidableEq K] [DecidableEq I] (address : I → K) (inj : Function.Injective address)
    (event : (I → V) → Prop) :
    eventMass (fun oracle : K → V => event (oracle ∘ address)) = eventMass event := by
  classical
  let Outside := {k : K // k ∉ Set.range address} → V
  let split : (K → V) ≃ (I → V) × Outside :=
    (Equiv.piEquivPiSubtypeProd (· ∈ Set.range address) (fun _ => V)).trans
      (Equiv.prodCongr ((Equiv.ofInjective address inj).symm.arrowCongr (Equiv.refl V)) (Equiv.refl Outside))
  exact (eventMass_congr split (fun p => event p.1)).trans (eventMass_fst event)

theorem oracle_setup_mass (event : (SetupSeed × Entry → Stream) → Prop) :
    eventMass (fun oracle : OracleInput → Stream =>
      event (fun p : SetupSeed × Entry => oracle (oracleInput p.1 p.2))) = eventMass event :=
  restriction_mass _ oracleInput_joint_injective event

attribute [local irreducible] eventMass sample

theorem oracle_sampler_error (seed : SetupSeed) (event : KeyCoefficients → Prop) :
    |eventMass (fun oracle : OracleInput → Stream => event (sample (oracle ∘ oracleInput seed))) -
      eventMass event| < 1 / (2^1132 : ℚ) := by
  have eqn := restriction_mass (oracleInput seed) (oracleInput_injective seed) (event ∘ sample)
  change |eventMass (fun oracle : OracleInput → Stream => (event ∘ sample) (oracle ∘ oracleInput seed)) - _| < _
  rw [eqn]
  exact sampler_event_error event

def blockWords (out : List UInt8) : Stream := fun k =>
  let bytes := (out.drop (8 * k.val)).take 8
  ⟨wordValue bytes, (wordValue_lt bytes).trans_le <|
    calc
      256 ^ bytes.length ≤ 256 ^ 8 := Nat.pow_le_pow_right (by decide) (List.length_take_le ..)
      _ = 2^64 := by decide⟩

theorem blockWords_values (out : List UInt8) :
    words (blockWords out) = (List.range 84).map (fun k => wordValue ((out.drop (8*k)).take 8)) := by
  apply List.ext_getElem
  · simp only [words,List.length_ofFn,List.length_map,List.length_range]
  · intros
    simp only [words,blockWords,List.getElem_ofFn,List.getElem_map,List.getElem_range]

def shakeWords (input : OracleInput) : Stream :=
  blockWords (shake128 (List.ofFn input) (8 * keyWords))

theorem shakeWords_query (seed : SetupSeed) (e : Entry) :
    words (shakeWords (oracleInput seed e)) = keyStream (List.ofFn seed) e.1.val e.2.val := by
  rw [shakeWords,blockWords_values,oracleInput_bytes]
  rfl

theorem shake_sample_key (seed : SetupSeed) (e : Entry) (t : Fin 64) :
    sample (shakeWords ∘ oracleInput seed) e t =
      (deriveKey Params.v1Modulus 64 17 (2^19) (List.ofFn seed) e.1 e.2).coeff t := by
  unfold sample
  exact read_keyElement _ _ _ _ (shakeWords_query seed e) t

end ProtogaLattice.Exec.IdealDR011
