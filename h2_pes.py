import numpy as np
import matplotlib.pyplot as plt
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import SLSQP
from qiskit.primitives import StatevectorEstimator as Estimator

distances = np.arange(0.5, 2.5, 0.1)
vqe_energies = []

for i, dist in enumerate(distances):
    driver = PySCFDriver(atom=f"H 0 0 0; H 0 0 {dist:.2f}", basis="sto3g")
    problem = driver.run()

    mapper = JordanWignerMapper()
    qubit_op = mapper.map(problem.second_q_ops()[0])

    hf_state = HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper
    )
    ansatz = UCCSD(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
        initial_state=hf_state
    )

    estimator = Estimator(default_precision=0.0)
    optimizer = SLSQP(maxiter=1000)
    vqe = VQE(estimator=estimator, ansatz=ansatz, optimizer=optimizer)

    result = vqe.compute_minimum_eigenvalue(qubit_op)
    total_energy = result.eigenvalue.real + problem.nuclear_repulsion_energy
    vqe_energies.append(total_energy)

    print(f"[{i+1:2d}/{len(distances)}] Distance: {dist:.2f} Å  |  Energy: {total_energy:.6f} Ha")

min_idx = np.argmin(vqe_energies)
eq_distance = distances[min_idx]
eq_energy = vqe_energies[min_idx]

print(f"\nEquilibrium bond length: {eq_distance:.2f} Å  (known: 0.74 Å)")
print(f"Minimum energy:          {eq_energy:.6f} Ha  (known: -1.137270 Ha)")

plt.figure(figsize=(9, 5))
plt.plot(distances, vqe_energies, 'bo-', linewidth=2, markersize=5, label='VQE (STO-3G)')
plt.axvline(x=eq_distance, color='gray', linestyle='--', alpha=0.6, label=f'Equilibrium: {eq_distance:.2f} Å')
plt.axhline(y=eq_energy, color='red', linestyle='--', alpha=0.4, label=f'Min energy: {eq_energy:.4f} Ha')
plt.scatter([eq_distance], [eq_energy], color='red', zorder=5, s=80)
plt.xlabel('H─H Bond Distance (Å)', fontsize=12)
plt.ylabel('Ground State Energy (Hartree)', fontsize=12)
plt.title('H₂ Potential Energy Surface via VQE', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('h2_pes.png', dpi=150)
plt.show()

print("\nPlot saved as h2_pes.png")