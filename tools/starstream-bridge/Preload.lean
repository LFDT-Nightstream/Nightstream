import Batteries.Tactic.OpenPrivate
import Fixture
import TraceRefinement.Statement

open StarstreamCircuit TraceRefinement
open ProtogaLattice.Protocols.Memory (Plan)
open ProtogaLattice.Protocols.Memory.MemoryTrace

namespace JointBridge

private def smallRegions : List Region := [
  ⟨5760,[6]⟩, ⟨3072,[9]⟩, ⟨5824,[6]⟩, ⟨5888,[6]⟩, ⟨5952,[6]⟩,
  ⟨6016,[6]⟩, ⟨6080,[6]⟩, ⟨6144,[6]⟩, ⟨6208,[6]⟩, ⟨6336,[4]⟩,
  ⟨6352,[4]⟩, ⟨6368,[4]⟩, ⟨3584,[4,5]⟩, ⟨6272,[5]⟩, ⟨6304,[5]⟩,
  ⟨4096,[5,4]⟩, ⟨0,[8]⟩, ⟨2048,[5,5]⟩, ⟨256,[6]⟩, ⟨320,[5]⟩,
  ⟨0,[7,4]⟩, ⟨5376,[7]⟩, ⟨5504,[7]⟩, ⟨4608,[8]⟩, ⟨4864,[8]⟩,
  ⟨5120,[8]⟩, ⟨5632,[7]⟩]

private def smallBinding : Binding := ⟨fun i => smallRegions[i]?⟩

private theorem otherRegions (i : Nat) (r : Region) (region : smallBinding.region i = some r)
    (hm : i ≠ 16) (hk : i ≠ 18) (hp : i ≠ 19) (ht : i ≠ 22) :
    isRam circuit.catalog i = true ∧ (r.base + r.size ≤ 5504 ∨ 5632 ≤ r.base) := by
  have checked : ∀ j : Fin smallRegions.length, j.val ≠ 16 → j.val ≠ 18 → j.val ≠ 19 →
      j.val ≠ 22 → isRam circuit.catalog j.val = true ∧
        (smallRegions[j].base + smallRegions[j].size ≤ 5504 ∨ 5632 ≤ smallRegions[j].base) := by
    decide
  obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.mp region
  exact checked ⟨i, lt⟩ hm hk hp ht

private theorem onePart {b w : Nat} {a : Address} (fits : (Region.mk b [w]).Fits a) :
    ∃ n : Nat, a = [(n : Int)] ∧ n < 2^w := by
  cases fits with
  | cons h tail =>
    cases tail
    obtain ⟨n,rfl⟩ := Int.eq_ofNat_of_zero_le h.1
    exact ⟨n, rfl, by exact_mod_cast h.2⟩

private theorem zeroRegion {r : Region} {a : Address} (fits : r.Fits a)
    (outside : r.base + r.size ≤ 5504 ∨ 5632 ≤ r.base) :
    ¬ (5504 ≤ r.addr a ∧ r.addr a < 5632) := by
  have h : packParts r.widths a < r.size := packParts_lt fits
  unfold Region.addr
  omega

private def smallRom (methods : List MethodHash) (signers : List UInt64) (i : Nat) : Nat :=
  if i < 256 then
    match methods[i / 8]? with
    | some h => (h ⟨i % 8, by omega⟩).toNat
    | none => 0
  else if i < 320 then
    match signers[(i - 256) / 2]? with
    | some k => if (i - 256) % 2 = 0 then k.toNat % 2^32 else k.toNat / 2^32
    | none => 0
  else if i < 352 ∧ i - 320 < signers.length then 1 else 0

private def smallRam (owners : List UInt32) (i : Nat) : Nat :=
  if 5504 ≤ i ∧ i < 5632 then
    let addr := i - 5504
    if addr % 4 = 2 then
      match owners[addr / 4]? with
      | some owner => 4 * owner.toNat + 1
      | none => 0
    else 0
  else 0

private def smallPlan (methods : List MethodHash) (signers : List UInt64) (owners : List UInt32) :
    Plan where
  toGeometry := ⟨9, 13, 16, 896, 8704, 1, 64⟩
  rom := smallRom methods signers
  ram := smallRam owners

private theorem smallValid (methods : List MethodHash) (signers : List UInt64)
    (owners : List UInt32) (bound : ∀ o ∈ owners, o.toNat < 32) :
    (smallPlan methods signers owners).Valid := by
  refine ⟨?_, ?_, ?_⟩
  · change ProtogaLattice.Protocols.Memory.Geometry.Valid ⟨9, 13, 16, 896, 8704, 1, 64⟩
    exact ⟨by decide, by decide, by decide, by decide⟩
  · intro i _
    change smallRom methods signers i < 2^32
    unfold smallRom
    split
    · split
      · exact UInt32.toNat_lt _
      · decide
    · split
      · split
        · rename_i k _
          have h := k.toNat_lt
          split <;> omega
        · decide
      · split <;> decide
  · intro i _
    change smallRam owners i < 2^32
    unfold smallRam
    split
    · dsimp only
      split
      · split
        · rename_i owner h
          have := bound owner (List.mem_of_getElem? h)
          omega
        · decide
      · decide
    · decide

private theorem smallInitial (methods : List MethodHash) (signers : List UInt64)
    (owners : List UInt32) :
    smallBinding.Initial circuit.catalog (smallPlan methods signers owners)
      (initialMemory methods signers owners) := by
  have table : MethodMemory.table = 16 := by decide
  have keys : SignerROM.keyROM.memoryId = 18 := rfl
  have present : SignerROM.presentROM.memoryId = 19 := rfl
  have tokens : ResourceMemory.tokenOwners = 22 := by decide
  intro i r a region fits
  by_cases hm : i = 16
  · subst i
    have eq : r = ⟨0,[8]⟩ := Option.some.inj region.symm
    subst r
    obtain ⟨n, rfl, hn⟩ := onePart fits
    change initialMemory methods signers owners 16 [(n : Int)] = some (smallRom methods signers (0 + n) : Int)
    have lt : n < 256 := hn
    simp [initialMemory, SignerBridge.withSignerROM, withMethodROM, present, keys, table,
      smallRom, lt, show ((n : Int) / 8).toNat = n / 8 by omega,
      show ((n : Int) % 8).toNat = n % 8 by omega]
    cases methods[n / 8]? <;> rfl
  by_cases hk : i = 18
  · subst i
    have eq : r = ⟨256,[6]⟩ := Option.some.inj region.symm
    subst r
    obtain ⟨n, rfl, hn⟩ := onePart fits
    change initialMemory methods signers owners 18 [(n : Int)] =
      some (smallRom methods signers (256 + n) : Int)
    simp [initialMemory, SignerBridge.withSignerROM, present, keys, smallRom,
      show 256 + n < 320 by omega, show ((n : Int) / 2).toNat = n / 2 by omega]
    cases signers[n / 2]? with
    | none => rfl
    | some k =>
      dsimp only
      congr 1
      split <;> split <;> omega
  by_cases hp : i = 19
  · subst i
    have eq : r = ⟨320,[5]⟩ := Option.some.inj region.symm
    subst r
    obtain ⟨n, rfl, hn⟩ := onePart fits
    change initialMemory methods signers owners 19 [(n : Int)] =
      some (smallRom methods signers (320 + n) : Int)
    simp [initialMemory, SignerBridge.withSignerROM, present, smallRom,
      show ¬320 + n < 256 by omega, show 320 + n < 352 by omega]
    split <;> rfl
  by_cases ht : i = 22
  · subst i
    have eq : r = ⟨5504,[7]⟩ := Option.some.inj region.symm
    subst r
    obtain ⟨n, rfl, hn⟩ := onePart fits
    change initialMemory methods signers owners 22 [(n : Int)] =
      some (smallRam owners (5504 + n) : Int)
    simp [initialMemory, SignerBridge.withSignerROM, present, keys, withMethodROM, table,
      withTokenOwners, tokens, smallRam, show 5504 + n < 5632 by omega,
      show ((n : Int) / 4).toNat = n / 4 by omega,
      show (n : Int) % 4 = 2 ↔ n % 4 = 2 by omega]
    split
    · cases owners[n / 4]? <;> simp [coroutineCode, Encoding.packCoroutine, Encoding.CoroutineKind.Utxo]
    · rfl
  obtain ⟨ram, outside⟩ := otherRegions i r region hm hk hp ht
  rw [ite_eq_left ram]
  change initialMemory methods signers owners i a = some (smallRam owners (r.addr a) : Int)
  rw [smallRam, ite_eq_right (zeroRegion fits outside)]
  unfold initialMemory SignerBridge.withSignerROM withMethodROM withTokenOwners zeroMemory
  cases a with
  | nil => simp [present, keys, table, tokens, hm, hk, hp, ht]
  | cons x xs =>
    cases xs <;> simp [present, keys, table, tokens, hm, hk, hp, ht]

private theorem smallDisjoint : smallBinding.Disjoint circuit.catalog := by
  have checked : ∀ i j : Fin smallRegions.length, i.val ≠ j.val →
      isRam circuit.catalog i.val = isRam circuit.catalog j.val →
      smallRegions[i].base + smallRegions[i].size ≤ smallRegions[j].base ∨
        smallRegions[j].base + smallRegions[j].size ≤ smallRegions[i].base := by
    decide +kernel
  intro i j ri rj hi hj neq same
  obtain ⟨li, rfl⟩ := List.getElem?_eq_some_iff.mp hi
  obtain ⟨lj, rfl⟩ := List.getElem?_eq_some_iff.mp hj
  exact checked ⟨i, li⟩ ⟨j, lj⟩ neq same

private theorem smallCoverage :
    ∀ m ∈ circuit.catalog, ∃ r, smallBinding.region m.memoryId = some r ∧
      r.base + r.size ≤ if isRam circuit.catalog m.memoryId then 8192 else 512 := by
  have checked : circuit.catalog.all (fun m =>
      (smallBinding.region m.memoryId).any fun r =>
        decide (r.base + r.size ≤ if isRam circuit.catalog m.memoryId then 8192 else 512)) = true := by
    decide
  intro m mem
  have size := List.all_eq_true.mp checked m mem
  cases h : smallBinding.region m.memoryId with
  | none => simp [h] at size
  | some r => exact ⟨r, rfl, by simpa [h] using size⟩

private theorem smallDistinct : (circuit.catalog.map MemorySpec.memoryId).Nodup := by decide

private theorem smallState (n : Nat) :
    initialCarried n = Fin.ofNat _ n :: (initialCarried 0).drop 1 ∧
    (initialCarried n).length = 37 := ⟨rfl, rfl⟩

#print axioms smallInitial
#print axioms smallValid
#print axioms smallDistinct
#print axioms smallState
#print axioms smallDisjoint
#print axioms smallCoverage

open private capturedRegions createMethods createRom createCarried from Fixture

private theorem regions_match :
    capturedRegions = (circuit.memories.map Prod.fst).zip smallRegions := by rfl

#print axioms regions_match

private def createPlan : Plan where
  toGeometry := ⟨9, 13, 16, 896, 8704, 1, 64⟩
  rom i := createRom[i]?.getD 0
  ram _ := 0

private theorem createPlan_eq : createPlan = smallPlan createMethods [] [] := by
  have rom : createPlan.rom = smallRom createMethods [] := by
    funext i
    have size : createRom.length = 8 * createMethods.length := by decide
    by_cases inside : i < createRom.length
    · have checked : ∀ j : Fin createRom.length, createPlan.rom j = smallRom createMethods [] j := by decide
      exact checked ⟨i, inside⟩
    have noMethod : createMethods[i / 8]? = none :=
      List.getElem?_eq_none (by omega)
    have zero : createRom[i]? = none :=
      List.getElem?_eq_none (Nat.le_of_not_gt inside)
    simp [createPlan, zero, smallRom, noMethod]
  have ram : createPlan.ram = smallRam [] := by
    funext i
    simp [createPlan, smallRam]
  change Plan.mk _ createPlan.rom createPlan.ram = _
  rw [rom, ram]
  rfl

private theorem createStart :
    (initialCarried createMethods.length).map Fin.val = createCarried ∧
    createMethods.length < ProtogaLattice.Params.v1Modulus ∧ createMethods.Nodup ∧
    createPlan.Valid ∧ smallBinding.Initial circuit.catalog createPlan
      (initialMemory createMethods [] []) := by
  rw [createPlan_eq]
  exact ⟨by decide, by decide, by decide, smallValid _ _ _ (by simp), smallInitial _ _ _⟩

#print axioms createPlan_eq
#print axioms createStart


open IoRows
open private createStatement createRoots createOutput createDigest from Fixture

private theorem validCreate : ValidStatement createStatement createRoots := by
  constructor <;> decide +kernel

private theorem createIO : ioDigest createOutput = createDigest := by
  funext i
  have h : ∀ j, ioDigest createOutput j = createDigest j := by decide +kernel
  exact h i

#print axioms validCreate
#print axioms createIO

end JointBridge
