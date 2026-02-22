import numpy as np
from scipy.signal import spectrogram
import matplotlib.pyplot as plt
from mayawaves.coalescence import Coalescence
#
# Frequency ($Hz/M$) vs. Time ($t/M$) vs. Power ($dB$) Spectrogram analysis and visualization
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
# File paths to gravitational wave data
file_paths = [
    "/home/home/mayawave/GT0380.h5",
    "/home/home/mayawave/GT0379/GT0379.h5",
    "/home/home/mayawave/GT0378/GT0378.h5",
    "/home/home/mayawave/GT0376/GT0376.h5",
    "/home/home/mayawave/GT0374/GT0374.h5",
    "/home/home/mayawave/GT0372/GT0372.h5",
    "/home/home/mayawave/GT0371/GT0371.h5",
    "/home/home/mayawave/GT0370/GT0370.h5",
]

# Labels for the datasets
labels = ["GT0380", "GT0379", "GT0378", "GT0376", "GT0374", "GT0372", "GT0371", "GT0370"]
massratios = ["2.35", "2.2", "2.05", "1.9", "1.6", "1.45", "1.3", "1.15"]

# Uniform time array for interpolation
new_time = np.arange(0, 1751, 1)
i=0
for file_path, label in zip(file_paths, labels):
    m=massratios[i]
    # Process each dataset
    coalescence = Coalescence(file_path)
    time_strain, rh_plus, rh_cross = coalescence.strain_for_mode(l=2, m=2)
    
    # Interpolate the strain data
    interp_rh_plus = np.interp(new_time, time_strain, rh_plus)
    interp_rh_cross = np.interp(new_time, time_strain, rh_cross)
    
    # Compute amplitude as sqrt(rh_plus^2 + rh_cross^2)
    amplitude = np.sqrt(interp_rh_plus**2 + interp_rh_cross**2)
    
    # Compute spectrogram for amplitude
    frequencies, times, Sxx_amplitude = spectrogram(amplitude, fs=1, nperseg=128, noverlap=96)
    
    # Plot Spectrogram Heatmap
    plt.figure(figsize=(12, 8))
    plt.pcolormesh(times, frequencies, 10 * np.log10(Sxx_amplitude), shading='auto', cmap='viridis')
    #plt.colorbar(label='Power (dB)')
    cbar = plt.colorbar(label='Power (dB)')
    cbar.ax.tick_params(labelsize=18)  # Change the font size of colorbar tick labels
    cbar.set_label('Power (dB)', fontsize=18)  # Change the font size of the colorbar lab
    plt.xlabel('Time $(t/M)$', fontsize=18)
    plt.ylabel('Frequency $(Hz/M)$', fontsize=16)
    plt.title(f'Frequency ($Hz/M$) vs. Time ($t/M$) vs. Power ($dB$) Spectrogram \nfor {label}, q={m}', fontsize=18)
    plt.tight_layout()
    plt.savefig(f"{label}_spectrogram.png")
    i+=1
