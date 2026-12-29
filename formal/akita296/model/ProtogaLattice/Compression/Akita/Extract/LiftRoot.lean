import ProtogaLattice.Compression.Akita.Extract.LiftSource
import ProtogaLattice.Compression.Akita.Extract.BatchChain

namespace ProtogaLattice.Compression.Akita.Extract

open ProtogaLattice.Compression.Checkpoint
open ProtogaLattice.Compression (Game)

attribute [local instance low] Classical.propDecidable

variable {n : ℕ} {B : Batch (Fin n)} {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E] [DecidableEq E]
  [Algebra Zq E] {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord]

variable {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E} {key : (g : Fin n) → Key (B.shape g)}
  {openKey : B.OpenKey} {claim : Wire → B.Claim E} {μ : ℕ} {fits : B.cells ≤ 2 ^ μ}
  {base digits : ℕ} {room : B.quotientRoom digits ≤ 2 ^ μ} {batch : ℕ}
  {rowsFit : B.rowCount + 1 ≤ 2 ^ batch} {block : B.Block → Coord}
  {decode : (g : Fin n) → Slot → Option (Rq (B.carrierDegree g))} {read : Reader Wire}
  {mass : Fin n → ℕ} {start : ℕ}

/-- The batching root over a level with opening groups on the quotient-lift route over a last
packing fold is a suffix from the stage 0: `batchRootChain_suffix` with the checks for
`Batch.liftedReduction`. `Tier.Suffix.extract_sound`, `Tier.Suffix.extraction_le` and
`Tier.Suffix.runs_le` are its extraction theorem. -/
theorem liftRoot_suffix [Nonempty Coord] {S' : Shape} {O' : OpeningShape S'}
    {fold' : Descriptor} {β' : Module.Basis (Fin O'.planes) Zq E} {key' : Key S'}
    {openKey' : OpeningKey O'} {claim' : Wire → Claim O' E} {μ' : ℕ}
    {fits' : O'.cells fold' ≤ 2 ^ μ'} {batch' : ℕ} {rowsFit' : O'.rowCount + 1 ≤ 2 ^ batch'}
    {block' : Fin S'.blocks → Coord} {decode' : Slot → Option (Rq O'.carrierDegree)} {weight' : ℕ}
    {commit : Wire → (g : Fin n) → (B.shape g).Payload} {value : Wire → Fin n → E}
    {place : Wire → Fin n → List E} {next : Wire → S'.Payload}
    {witnessOf : Wire → Witness O' fold'} {peak : Fin n → ℕ} {peak' : ℕ}
    (injective : Function.Injective block)
    (units : ∀ g, UnitDifferences {challenge | ∃ slot, decode g slot = some challenge})
    (sparse : ∀ g challenge, (∃ slot, decode g slot = some challenge) →
      Sparse (mass g) (peak g) challenge)
    (response : ∀ g, 2 ≤ (B.fold g).responseBase)
    (uniform : ∀ g, (B.shape g).certifiedBase = base) (small : base < fieldModulus)
    (varsFit : μ ≤ Fintype.card Coord) (batchFit : batch ≤ Fintype.card Coord)
    (groupsFit : n ≤ Fintype.card Coord) (injective' : Function.Injective block')
    (units' : UnitDifferences {challenge | ∃ slot, decode' slot = some challenge})
    (sparse' : ∀ challenge, (∃ slot, decode' slot = some challenge) →
      Sparse weight' peak' challenge)
    (base' : 2 ≤ fold'.responseBase) (small' : S'.certifiedBase < fieldModulus)
    (varsFit' : μ' ≤ Fintype.card Coord) (batchFit' : batch' ≤ Fintype.card Coord) :
    Tier.Suffix
      (rootAccepts
        (liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read
          mass 1)
        (clearFold β' key' openKey' claim' μ' fits' batch' rowsFit' block' decode' read weight'
          (liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read
            mass 1).finish) commit value place read next witnessOf) 0
      (RootOpens commit value place key mass)
      (batchRoot
        (liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read
          mass 1)
        (clearFold β' key' openKey' claim' μ' fits' batch' rowsFit' block' decode' read weight'
          (liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode read
            mass 1).finish) commit value place read next witnessOf)
      (1 / Fintype.card E / 2 ^ Root.rootBits n +
        ((liftBatch β key openKey claim μ fits base digits room batch rowsFit block decode
            read mass 1).levelError +
          (clearFold β' key' openKey' claim' μ' fits' batch' rowsFit' block' decode' read
              weight' (liftBatch β key openKey claim μ fits base digits room batch rowsFit block
                decode read mass 1).finish).levelError))
      (1 + (∑ g, (B.shape g).blocks + 1 + (S'.blocks + 1)))
      (2 * (2 * (∑ g, (B.shape g).blocks + 1) * (2 * (S'.blocks + 1)))) :=
  batchRoot_suffix B.card_block
    (liftBatch_valid injective units sparse response uniform small varsFit batchFit)
    (clearFold_valid injective' units' sparse' base' small' varsFit' batchFit')
    (exists_fair_fields groupsFit) rfl rfl rfl rfl
    (fun _ _ table other => foldCheck_bare _ _ _ _ table other)
    (fun _ r2 v opened => ⟨r2, v, rfl, opened⟩)

end ProtogaLattice.Compression.Akita.Extract
