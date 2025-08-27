"""
Save and Load Network Example.

Demonstrates training a network, saving it to disk, loading it back,
and verifying that the loaded network produces identical results.
"""
import numpy as np
from neuroevolution import train_network, save_network, load_network

# Simple function to approximate: f(x) = 2*x + 1
X_train = np.array([[-1], [0], [1], [2]]).reshape(-1, 1)
y_train = 2 * X_train + 1

def fitness_function(network):
    """Evaluate network on linear regression task."""
    predictions = np.array([network.feedforward(x) for x in X_train])
    mse = np.mean((predictions.flatten() - y_train.flatten()) ** 2)
    return -mse

# Train the network
print("Training network to approximate f(x) = 2*x + 1...")
result = train_network(
    fitness_function=fitness_function,
    network_shape=[1, 4, 1],
    activation_function='tanh',
    output_activation_function='linear',
    population_size=20,
    generations=50
)

original_network = result['best_network']

# Test original network
test_x = np.array([[1.5]])
original_output = original_network.feedforward(test_x)
print(f"Original network: f(1.5) = {original_output[0][0]:.3f}")

# Save the network
filename = 'linear_network.pkl'
save_network(original_network, filename)
print(f"Network saved as '{filename}'")

# Load the network
loaded_network = load_network(filename)
print(f"Network loaded from '{filename}'")

# Test loaded network
loaded_output = loaded_network.feedforward(test_x)
print(f"Loaded network: f(1.5) = {loaded_output[0][0]:.3f}")

# Verify they're identical
if np.allclose(original_output, loaded_output):
    print("✓ Save/load successful - outputs are identical!")
else:
    print("✗ Save/load failed - outputs differ!")

# Clean up
import os
os.remove(filename)
print(f"Cleaned up '{filename}'")
