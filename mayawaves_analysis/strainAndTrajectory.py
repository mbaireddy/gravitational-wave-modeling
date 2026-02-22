import mayawaves
import os 
import matplotlib.pyplot as plt
import numpy as np
from mayawaves.utils.postprocessingutils import create_h5_from_simulation
from mayawaves.coalescence import Coalescence

#
# Strain and trajectory analysis and visualization
#
# using MAYAWAVES library
# @software{Ferguson_mayawaves_2023,
#    author = {Ferguson, Deborah and Anne, Surendra and Gracia-Linares, Miguel and Iglesias, Hector and Jan, Aasim and Martinez, Erick and Lu, Lu and Meoni, Filippo and Nowicki, Ryan and Trostel, Max and Tsao, Bing-Jyun and Valorz, Finny},
#    doi = {10.5281/zenodo.10035526},
#    month = oct,
#    title = {{mayawaves}},
#    url = {https://github.com/MayaWaves/mayawaves},
#    version = {v2023.10},
#    year = {2023}
# }

example_simulation = "/home/home/mayawave/D11_q5_a1_-0.362_-0.0548_-0.64_a2_-0.0013_0.001_-0.0838_m533.33"
output_directory = "/home/home/mayawave"
example_h5_filename = "/home/home/mayawave/GT0370/GT0370.h5"
coalescence = Coalescence(example_h5_filename)

#Read the Weyl scalar data 4 for a given mode and extraction radius
time_psi4, real, imag = coalescence.psi4_real_imag_for_mode(l=2, m=2, extraction_radius=75)
plt.plot(time_psi4, real, label='Blue Line')
plt.plot(time_psi4, imag, label='Blue Line')
plt.xlabel('t/M')
plt.ylabel(r'      $\Psi_{4. 22}$')
plt.axvline(x=968, c='#05fc7d', linestyle='--')
plt.axvline(x=1070, c='#0599fc', linestyle='--')
plt.tight_layout()
plt.legend()
plt.savefig("weyl4scalar_outgoingradiation.png")
plt.clf()

# Read strain data GT0370
time_strain_extrapolated, rh_plus_extrapolated, rh_cross_extrapolated = coalescence.strain_for_mode(l=2, m=2)
plt.title("Gravitational Wave Strain GT0370, q=1.15")
plt.axvline(x=968, c='#05fc7d', linestyle='--', label=r"Inspiral")
plt.axvline(x=1070, c='#0599fc', linestyle='--', label=r"Ringdown")
plt.plot(time_strain_extrapolated, rh_plus_extrapolated, label=r"$h_+$")  # Label for the first dataset
plt.plot(time_strain_extrapolated, rh_cross_extrapolated, label=r"$h_\times$")
plt.xlabel('Time ($t/M$)')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_GT0370.png")
plt.clf()

#GT0370 Obtain the CompactObject objects associated with the larger object (primary) and smaller object (secondary)
primary_compact_object = coalescence.primary_compact_object
secondary_compact_object = coalescence.secondary_compact_object
#object trajectory data
time, primary_position = primary_compact_object.position_vector
time, secondary_position = secondary_compact_object.position_vector
plt.title("Trajectory data for GT0370, q=1.15")
plt.plot(primary_position[:, 0], primary_position[:, 1], label="Primary")
plt.plot(secondary_position[:, 0], secondary_position[:, 1], label="Secondary")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right', fontsize=8)
plt.savefig("trajectory_GT0370.png")
plt.clf()

# Read strain data GT0372
example_h5_filename1 = "/home/home/mayawave/GT0372/GT0372.h5"
coalescence1 = Coalescence(example_h5_filename1)
time_strain_extrapolated1, rh_plus_extrapolated1, rh_cross_extrapolated1 = coalescence1.strain_for_mode(l=2, m=2)
plt.title("Gravitational Wave Strain GT0372, q=1.45")
plt.axvline(x=986, c='#05fc7d', linestyle='--', label=r"Inspiral")
plt.axvline(x=1091, c='#0599fc', linestyle='--', label=r"Ringdown")
plt.plot(time_strain_extrapolated1, rh_plus_extrapolated1, label=r"$h_+$")  # Label for the first dataset
plt.plot(time_strain_extrapolated1, rh_cross_extrapolated1, label=r"$h_\times$")
plt.xlabel('Time ($t/M$)')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_GT0372.png")
plt.clf()

#GT0372 Obtain the CompactObject objects associated with the larger object (primary) and smaller object (secondary)
primary_compact_object1 = coalescence1.primary_compact_object
secondary_compact_object1 = coalescence1.secondary_compact_object
#object trajectory data
time1, primary_position1 = primary_compact_object1.position_vector
time1, secondary_position1 = secondary_compact_object1.position_vector
plt.title("Trajectory data for GT0372, q=1.45")
plt.plot(primary_position1[:, 0], primary_position1[:, 1], label="Primary")
plt.plot(secondary_position1[:, 0], secondary_position1[:, 1], label="Secondary")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right', fontsize=8)
plt.savefig("trajectory_GT0372.png")
plt.clf()

# Read strain data GT0376
example_h5_filename2 = "/home/home/mayawave/GT0376/GT0376.h5"
coalescence2 = Coalescence(example_h5_filename2)
time_strain_extrapolated2, rh_plus_extrapolated2, rh_cross_extrapolated2 = coalescence2.strain_for_mode(l=2, m=2)
plt.title("Gravitational Wave Strain GT0376, q=1.9")
plt.axvline(x=1044, c='#05fc7d', linestyle='--', label=r"Inspiral")
plt.axvline(x=1135, c='#0599fc', linestyle='--', label=r"Ringdown")
plt.plot(time_strain_extrapolated2, rh_plus_extrapolated2, label=r"$h_+$")  # Label for the first dataset
plt.plot(time_strain_extrapolated2, rh_cross_extrapolated2, label=r"$h_\times$")
plt.xlabel('Time ($t/M$)')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_GT0376.png")
plt.clf()

#GT0376 Obtain the CompactObject objects associated with the larger object (primary) and smaller object (secondary)
primary_compact_object2 = coalescence2.primary_compact_object
secondary_compact_object2 = coalescence2.secondary_compact_object
#object trajectory data
time2, primary_position2 = primary_compact_object2.position_vector
time2, secondary_position2 = secondary_compact_object2.position_vector
plt.title("Trajectory data for GT0376, q=1.9")
plt.plot(primary_position2[:, 0], primary_position2[:, 1], label="Primary")
plt.plot(secondary_position2[:, 0], secondary_position2[:, 1], label="Secondary")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right', fontsize=8)
plt.savefig("trajectory_GT0376.png")
plt.clf()

# Read strain data GT0380
example_h5_filename3 = "/home/home/mayawave/GT0380/GT0380.h5"
coalescence3 = Coalescence(example_h5_filename3)
time_strain_extrapolated3, rh_plus_extrapolated3, rh_cross_extrapolated3 = coalescence3.strain_for_mode(l=2, m=2)
plt.title("Gravitational Wave Strain GT0380, q=2.35")
plt.axvline(x=1096, c='#05fc7d', linestyle='--', label=r"Inspiral")
plt.axvline(x=1204, c='#0599fc', linestyle='--', label=r"Ringdown")
plt.plot(time_strain_extrapolated3, rh_plus_extrapolated3, label=r"$h_+$")  # Label for the first dataset
plt.plot(time_strain_extrapolated3, rh_cross_extrapolated3, label=r"$h_\times$")
plt.xlabel('Time ($t/M$)')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_GT0380.png")
plt.clf()

#GT0380 Obtain the CompactObject objects associated with the larger object (primary) and smaller object (secondary)
primary_compact_object3 = coalescence3.primary_compact_object
secondary_compact_object3 = coalescence3.secondary_compact_object
#object trajectory data
time3, primary_position3 = primary_compact_object3.position_vector
time3, secondary_position3 = secondary_compact_object3.position_vector
plt.title("Trajectory data for GT0380, q=2.35")
plt.plot(primary_position3[:, 0], primary_position3[:, 1], label="Primary")
plt.plot(secondary_position3[:, 0], secondary_position3[:, 1], label="Secondary")
plt.gca().set_aspect('equal', adjustable='box')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(loc='upper right', fontsize=8)
plt.savefig("trajectory_GT0380.png")
plt.clf()

# Read strain data
time_strain_extrapolated, rh_plus_extrapolated, rh_cross_extrapolated = coalescence.strain_for_mode(l=2, m=2)
plt.plot(time_strain_extrapolated, abs(rh_plus_extrapolated), label=r"$h_+$")  # Label for the first dataset
plt.plot(time_strain_extrapolated, abs(rh_cross_extrapolated), label=r"$h_\times$")
plt.axvline(x=150, c='#a9a9a9', linestyle='--')
plt.xlabel('t/M')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_absvalue.png")
plt.clf()


np.sqrt(rh_plus_extrapolated**2 + rh_cross_extrapolated**2)

# Read strain data
time_strain_extrapolated, rh_plus_extrapolated, rh_cross_extrapolated = coalescence.strain_for_mode(l=2, m=2)
plt.plot(time_strain_extrapolated, np.sqrt(rh_plus_extrapolated**2 + rh_cross_extrapolated**2), label=r"$GT0380$")  # Label for the first dataset
plt.axvline(x=150, c='#a9a9a9', linestyle='--')
plt.xlabel('t/M')
plt.ylabel(r'$rh_{22}$')
plt.tight_layout()
plt.legend()
plt.savefig("strainovertime_amp.png")
plt.clf()


time_strain_extrapolated = np.linspace(0, 300, 1000)  # Simulated time array
rh_plus_extrapolated = np.sin(2 * np.pi * time_strain_extrapolated / 100) * np.exp(-0.005 * (time_strain_extrapolated - 150)**2)  # h+
rh_cross_extrapolated = np.cos(2 * np.pi * time_strain_extrapolated / 100) * np.exp(-0.005 * (time_strain_extrapolated - 150)**2)  # h×

# Create the plot
plt.plot(time_strain_extrapolated, rh_plus_extrapolated, label=r"$h_+$ (Plus Polarization)")
plt.plot(time_strain_extrapolated, rh_cross_extrapolated, label=r"$h_\times$ (Cross Polarization)")
plt.axvline(x=150, c='#a9a9a9', linestyle='--', label="Merger Time")

# Add labels, legend, and title
plt.xlabel('t/M')
plt.ylabel(r'$rh_{22}$')
plt.title('Simulated Gravitational Wave Polarizations')
plt.legend()

# Adjust layout and save the plot
plt.tight_layout()
plt.savefig("simulated_gravitational_wave_polarizations.png")
plt.clf()

print(f"initial horizon mass of primary BH: {primary_compact_object.initial_horizon_mass}")
print(f"initial horizon mass of secondary BH: {secondary_compact_object.initial_horizon_mass}")
print(f"initial irreducible mass of primary BH: {primary_compact_object.initial_irreducible_mass}")
print(f"initial irreducible mass of secondary BH: {secondary_compact_object.initial_irreducible_mass}")

# Compute amplitude from h+ and h×
amplitude = np.sqrt(rh_plus_extrapolated**2 + rh_cross_extrapolated**2)

# Plot amplitude vs time
plt.plot(time_strain_extrapolated, amplitude, label="Amplitude")
plt.axvline(x=150, c='#a9a9a9', linestyle='--', label="Merger Time")

# Add labels, legend, and title
plt.xlabel('t/M')
plt.ylabel('Amplitude')
plt.title('Gravitational Wave Amplitude vs. Time')
plt.legend()

# Adjust layout and save the plot
plt.tight_layout()
plt.savefig("amplitude_vs_time.png")




coalescence.set_radiation_frame()
coalescence.close()