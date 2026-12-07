import ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest
import ProtogaLattice.Proofs.Compression.Akita.Setup.ScheduleCapacity

/-!
# Pinned Akita root instance descriptor for each of the six key30 opening schedules

Akita d50f700, `akita-config/src/transcript_binding.rs::transcript_instance_descriptor`,
`akita-types/src/instance_descriptor/mod.rs` and `OpeningClaimsLayout::opening_batch_digest`.
The registered setup uses the sample Akita seed, Lagrange basis and direct setup checks.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRootDescriptor

structure ScheduleDigests where
  row : BitVec 256
  effectiveSchedule : BitVec 256
  grindingPlan : BitVec 256

/-- Native row selection, effective schedule and grinding-plan digests of the checked-in
key30 schedule artifacts. `compare_kind15_root_descriptors` compares the complete serialization. -/
def catalog : List ((ℕ × ℕ) × ScheduleDigests) :=
  [
    ((26,27), ⟨0x7dc6e7dbdf71c7e3ce603ee49e954925f958c9d48584529ca16ca60339af0620,
      0xa99a1beb4f135069bbb12afa377093e526c371abebd5ee26451729f632c9e93f,
      0x1d7943e924d86ef2e5357e5ef6cb07b27de6236ae245a4fdde85b518b51bf7d7⟩),
    ((27,28), ⟨0x651ce9b98ba926450191fc0f51c4463d2e9c8fd7e77b3d3e41c65fe84ea0ec9e,
      0x1985b35567a4bca42c9e94f6606d86e6a11cdd49ee5a779582e56941ae761cc6,
      0x04ae9e9956c5ef8f40076e9389e3e11cfbbf56ed683bd5cfa6efb16f441e89a7⟩),
    ((28,29), ⟨0xb448f9f474d69ab8f2683c39c316c910b0e346f1b41be4e9ab637f4ae9c57f4f,
      0x10b828cd0690c460733045c40aae35f77387ab7f087e5cfd7a4f7be4f9969a63,
      0x96b1fdfc816e5cb7316d29a9a56de6d2b3aa587f2363ae060e5f1637da02c8cb⟩),
    ((29,29), ⟨0x80b6c67bce7a5a5d4e6888836074588d5ae259b8f30face7752877e07ee09ae1,
      0xdceff623e354265f0e2be9f32f568cad3c5b0a3d8c874dbb783a246d247c7401,
      0x9d58bc72dd66281599268948f01c0ffc070bf5ab7b83713b89140264867be3f5⟩),
    ((29,30), ⟨0xdf2f3ce68c10f09c14993a8246cb9d2388b314b3ce3b90942f327dfe38c38787,
      0x2ddd8f98b56e22b75a91ed248e94712a65b20b9bea36deea705c801fcdc857ec,
      0x3fdce390ca61a8b96a4cfd2f20aa951000dd04fdc1e9b941126105a5c4a746f3⟩),
    ((30,30), ⟨0x6efeea01b7a00c6e43f5fcb83e1749ed32ca4af0c86905441eb0c18d9bee707e,
      0x87dc0b2e98c40bf3f5abbca513014131fa171b7ec4434c12275839f041bbbcfb,
      0x584f32f002f253e0a80e591b46c4d9f062c7fb5e22701f04bc605c633ed3f707⟩)]

theorem catalog_rows : catalog.map Prod.fst = CompressedSchedule.rows := rfl

private def words (xs : List ℕ) : List UInt8 := xs.flatMap (wordBytes 8)

private def digestBytes (d : BitVec 256) : List UInt8 := (wordBytes 32 d.toNat).reverse

private def setupSeed : List UInt8 :=
  [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0

private def header : List UInt8 :=
  words [6] ++ (wordBytes 32 Params.v1Modulus).reverse ++ words [1,2] ++
    words [3,64,0,1,4] ++ AkitaCommitmentDigest.sha3_256 setupSeed ++ words [0]

private def encode (w v : ℕ) (d : ScheduleDigests) : List UInt8 :=
  header ++ digestBytes d.row ++ digestBytes d.effectiveSchedule ++ digestBytes d.grindingPlan ++
    words [3,3,30,w,v,3,1,1,1,0] ++ AkitaCommitmentDigest.sha3_256 (words [3,30,1,w,1,v,1])

def descriptor (row : ℕ × ℕ) : Option (List UInt8) :=
  (catalog.lookup row).map (encode row.1 row.2)

theorem supported (row : ℕ × ℕ) : (descriptor row).isSome ↔ row ∈ CompressedSchedule.rows := by
  simp only [descriptor, Option.isSome_map, List.lookup_isSome_iff, beq_iff_eq, ← catalog_rows, List.mem_map]
  constructor <;> rintro ⟨p, h, eq⟩ <;> exact ⟨p, h, eq.symm⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRootDescriptor
