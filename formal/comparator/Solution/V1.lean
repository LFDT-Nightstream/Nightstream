import Trusted.V1
import ProtogaLattice.Claims.Security.Primitives

namespace ProtogaLattice.FrozenV1

open Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame SeededCheckpointTransfer

theorem pinned_acceptance : PinnedAcceptance := by
  intro e k st h8 seed B spans S four span key invalid plan offset budget raw runs
  by_cases pinned : key.bytes = CompressedTranscript.key30Bytes
  case neg => simp [AkitaRegisteredJoin.verifyRegisteredBits,pinned]
  simp only [AkitaRegisteredJoin.verifyRegisteredBits,pinned,ite_true,true_and,Option.bind_eq_some_iff,Option.map_eq_some_iff,
    CompressedVerifiedFile.checked,Option.filter_eq_some_iff,CompressedVerifiedFile.accepted,
    Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq]
  constructor
  · rintro ⟨bs,octets,f,⟨read,⟨⟨⟨⟨pin,rows⟩,zeros⟩,passing⟩,opening⟩⟩,eqn⟩
    exact ⟨pin,bs,f,octets,read,rows,zeros,passing,opening,eqn⟩
  · rintro ⟨pin,bs,f,octets,read,rows,zeros,passing,opening,eqn⟩
    exact ⟨bs,octets,f,⟨read,⟨⟨⟨⟨pin,rows⟩,zeros⟩,passing⟩,opening⟩⟩,eqn⟩

theorem terminal_witness : TerminalWitness := by
  intro b
  constructor
  · intro h
    obtain ⟨w,rfl,_⟩ := b.pareto_dominated h
    exact ⟨w,rfl,w.loaded,w.nz,w.kernel,w.energy⟩
  · rintro ⟨w,rfl,_⟩
    trivial

theorem seeded_witness : SeededWitnessAgreement := by
  intro seed out
  rfl

theorem history_recovery : HistoryRecovery := by
  intro depth base app header attack ext ε δstate δacc δsis
  exact Claims.PrimitiveSecurity.compact_split_keyed_history depth base app header attack ext ε δstate δacc δsis

end ProtogaLattice.FrozenV1
