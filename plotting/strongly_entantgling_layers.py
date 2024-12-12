import os
import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

# Create 'plots' directory if it doesn't exist
if not os.path.exists("plots"):
    os.makedirs("plots")

# Set the number of qubits (k) and number of layers (n)
k = 4  # Number of qubits
n = 3  # Number of layers

# Set up the device
dev = qml.device("default.qubit", wires=k)


# Define the circuit
@qml.qnode(dev)
def circuit(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(k))
    return qml.expval(qml.PauliZ(0))


# Initialize random weights
weights = np.random.rand(n, k, 3)

dev._circuit.draw(output="mpl")

# Different plotting options to explore
plot_options = [
    {"title": "Default Layout"},
    {"title": "Large Figure Size", "figsize": (16, 8)},
    {"title": "With Grid", "add_grid": True},
    {"title": "Custom Gate Colors", "customize": "gate_colors"},
    {"title": "Custom Wire Colors", "customize": "wire_colors"},
    {"title": "Custom Font Size", "fontsize": 14},
    {"title": "Dotted Lines", "customize": "dotted_wires"},
    {"title": "Thicker Wires", "customize": "thick_wires"},
    {"title": "Horizontal Orientation", "customize": "horizontal"},
    {"title": "Dark Theme", "customize": "dark_theme"},
]


# Function to customize the plot
def customize_plot(ax, option):
    if option == "gate_colors":
        for gate in ax.patches:
            gate.set_facecolor("#FF5733")
            gate.set_edgecolor("#FF5733")
    elif option == "wire_colors":
        for line in ax.lines:
            line.set_color("#33C1FF")
    elif option == "dotted_wires":
        for line in ax.lines:
            line.set_linestyle(":")
    elif option == "thick_wires":
        for line in ax.lines:
            line.set_linewidth(2)
    elif option == "horizontal":
        ax.invert_yaxis()  # Flip the y-axis for horizontal orientation
    elif option == "dark_theme":
        ax.set_facecolor("#333333")
        fig = ax.get_figure()
        fig.patch.set_facecolor("#333333")
        for gate in ax.patches:
            gate.set_facecolor("#AAAAAA")
            gate.set_edgecolor("white")
        for line in ax.lines:
            line.set_color("white")
        for text in ax.texts:
            text.set_color("white")
        ax.tick_params(axis="x", colors="white")
        ax.tick_params(axis="y", colors="white")


# Loop over the plotting options
for idx, plot_option in enumerate(plot_options):
    title = plot_option.get("title", f"Plot {idx+1}")
    figsize = plot_option.get("figsize", (12, 6))
    add_grid = plot_option.get("add_grid", False)
    fontsize = plot_option.get("fontsize", 12)
    customize = plot_option.get("customize", None)

    # Generate the circuit drawing
    fig, ax = qml.draw_mpl(circuit)(weights)

    # Set the title
    ax.set_title(title, fontsize=16)

    # Adjust figure size
    fig.set_size_inches(*figsize)

    # Add grid if specified
    if add_grid:
        ax.grid(True)

    # Customize font size
    for text in ax.texts:
        text.set_fontsize(fontsize)

    # Apply customizations
    if customize:
        customize_plot(ax, customize)

    # Save the figure
    filename = f"plots/strongly_entangling_layers_plot_{idx+1}.pdf"
    fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)  # Close the figure to free memory

    print(f"Saved plot {idx+1}: {filename}")
