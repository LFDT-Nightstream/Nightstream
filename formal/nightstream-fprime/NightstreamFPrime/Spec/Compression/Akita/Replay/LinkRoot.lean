import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkPack

/-! The link from the public statement to a root fold of three public groups on the replay (Akita
revision `d50f700`, `fold/root.rs`; ePrint 2026/1983, revision of 2026-11-23, Section 5.4,
"Combining the scalar claims", (72) with `φ = 1`, Theorem 10.46, "Batching root";
`RootLinked` of `Extract/BatchLevel.lean`).

The code absorbs the point `root.point.g` of each public group `g` and the values `openings` of
the public groups in the order of the groups, and draws the batching weights `ϑ` as the challenges
`row_coefficients`: three independent draws, not the powers of one challenge (difference (b) of
`decisions/akita-compression.md`). The runs of the relation have the groups in the order
`groupOrder` (the last group first); the run of the group `g` is the run at
`(groupOrder 3).symm g`, and its words are the commitment of the public group `g`.

- `step_absorb_point`, `step_absorb_values`: the absorb of `Value.point g` records the point of
  the public group `g`, and the absorb of `Value.values` records the values of the public groups.
- `batchRun_source`: the run of the group `g` reads the commitment of the public group `g`.
- `into_dot_three`: `Σ_i a_i·b_i` for three entries. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Steps

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The absorb of the point of the public group `g` records this point. -/
theorem step_absorb_point (i : ℕ) (key : Key) (g : ℕ) (s : Replayer) :
    recordedIn (((step pub proof messages i (.absorb key (.point g))).run).run s).2 key =
      recordedIn s key ++ (pub.groups[g]?.map (·.point)).getD #[] := by
  simp only [step, value]
  simp only [run_bind, run_pure, run_absorb, decodeExts_extBytes_array, run_record, run_modify]
  exact recordedIn_of_env rfl

/-- The absorb of the values of the public groups records them, in the order of the groups. -/
theorem step_absorb_values (i : ℕ) (key : Key) (s : Replayer) :
    recordedIn (((step pub proof messages i (.absorb key .values)).run).run s).2 key =
      recordedIn s key ++ pub.groups.flatMap (·.value) := by
  simp only [step, value]
  simp only [run_bind, run_pure, run_absorb, decodeExts_extBytes_array, run_record, run_modify]
  exact recordedIn_of_env rfl

end Steps

/-- The run of the relation of the group `g` of a fold with opening groups is the run at
`(groupOrder n).symm g`, and it reads the commitment of the public group `g`. -/
theorem batchRun_source {n : ℕ} (B : Batch (Fin n)) (g : Fin n) :
    (groupRun (fun k => B.shape (groupOrder n k)) B.openRank B.chain
      (fun k => .root (groupOrder n k).val) ((groupOrder n).symm g)).source = .root g.val := by
  unfold groupRun
  rw [pathRun_source]
  simp only [Equiv.apply_symm_apply]

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

omit [Fintype E] [DecidableEq E] in
/-- `Σ_i a_i·b_i` for three entries. -/
theorem into_dot_three {a b : Array Ext} (three : a.size = 3) (three' : b.size = 3) :
    ((dot a b).into : E) = ∑ g : Fin 3, (a.getD g Ext.zero).into * (b.getD g Ext.zero).into := by
  rcases a with ⟨_ | ⟨a0, _ | ⟨a1, _ | ⟨a2, _ | ⟨a3, l⟩⟩⟩⟩⟩ <;> simp at three
  rcases b with ⟨_ | ⟨b0, _ | ⟨b1, _ | ⟨b2, _ | ⟨b3, l⟩⟩⟩⟩⟩ <;> simp at three'
  unfold dot
  rw [← Array.foldl_toList, Array.toList_zip]
  simp [Fin.sum_univ_three, Ext.into_add, Ext.into_mul, Ext.into_zero]

end NightstreamFPrime.Spec.Compression.Akita.Replay
