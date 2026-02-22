import numpy as np
from scipy.signal import spectrogram
import matplotlib.pyplot as plt
from mayawaves.coalescence import Coalescence

#
# Frequency ($Hz/M$) vs. Time ($t/M$) for All Mass Ratios analysis and visualization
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
    "/home/home/mayawave/GT0374/GT0374.h5",  # cutoff 1200  
    "/home/home/mayawave/GT0372/GT0372.h5",  # Brown dataset
    "/home/home/mayawave/GT0371/GT0371.h5",  # Pink dataset
    "/home/home/mayawave/GT0370/GT0370.h5",
]

# Labels for the datasets
labels = ["GT0380", "GT0379", "GT0378", "GT0376", "GT0374", "GT0372", "GT0371", "GT0370"]
massratios = ["2.35", "2.2", "2.05", "1.9", "1.6", "1.45", "1.3", "1.15"]
# Uniform time array for interpolation
new_time = np.arange(0, 1751, 1)

# Create a figure for combined plotting
plt.figure(figsize=(12, 8))

i = 0
for file_path, label in zip(file_paths, labels):
    m = massratios[i]
    # Process each dataset
    coalescence = Coalescence(file_path)
    time_strain, rh_plus, rh_cross = coalescence.strain_for_mode(l=2, m=2)
    
    # Interpolate the strain data
    interp_h_plus = np.interp(new_time, time_strain, rh_plus)
    
    # Compute spectrogram for h+
    frequencies_h_plus, times_h_plus, Sxx_h_plus = spectrogram(interp_h_plus, fs=1, nperseg=128, noverlap=96)
    dominant_frequencies_h_plus = frequencies_h_plus[np.argmax(Sxx_h_plus, axis=0)]
    
    # Apply time cutoff for pink (GT0371) and brown (GT0372)
    if label in ["GT0371", "GT0372", "GT0374", "GT0376", "GT0380"]:
        mask = times_h_plus <= 1200  # Apply time cutoff
        times_h_plus = times_h_plus[mask]
        dominant_frequencies_h_plus = dominant_frequencies_h_plus[mask]
    if label in ["GT0380", "GT0379", "GT0378", "GT0376", "GT0374", "GT0372", "GT0371", "GT0370"]:
        mask = times_h_plus <= 1600  # Apply time cutoff
        times_h_plus = times_h_plus[mask]
        dominant_frequencies_h_plus = dominant_frequencies_h_plus[mask]
    
    # Plot the segment for this dataset
    plt.plot(times_h_plus, dominant_frequencies_h_plus, '-', label=f"{label}, q={m}")
    i+=1

# Customize the plot
plt.xlabel('Time ($t/M$)')
plt.ylabel('Frequency ($Hz/M$)')
plt.title('Frequency ($Hz/M$) vs. Time ($t/M$) for All Mass Ratios')
plt.legend(loc='upper right', fontsize='small')
plt.xlim(0, 1750)
plt.tight_layout()
plt.savefig("combined_dominant_frequencies_cutoff.png")

