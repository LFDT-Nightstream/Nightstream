import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedAccRegister
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedBundle
import tests.Meta.AxiomAudit

/-! # Axiom audit for the register with cubes past the first refresh -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.eval_towerCubeLo
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.eval_towerCubeHi
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.totalDegree_X_pow_le
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerCubeLo_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.towerCubeHi_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_cube_of_rows
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.tower_rows_of_cube
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerRows_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerCubes_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerCubes_cube_held
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerCubes_column
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerCubes_lane
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.AccRegister.towerCubes_rows
#audit_axioms ProtogaLattice.Exec.FqCCS.cubedBundle_rounds
#audit_axioms ProtogaLattice.Exec.FqCCS.cubedBundle_start
#audit_axioms ProtogaLattice.Exec.FqCCS.cubedBundle_final
