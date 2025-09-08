"""
Simple RNN example using neuroevolution.

Evolves an RNN to predict the next value in a sine wave sequence.
"""
import numpy as np
import matplotlib.pyplot as plt
from neuroevolution import train_rnn_network

# Generate sine wave data
length = 30
freq = 0.1
t = np.linspace(0, length * freq * 2 * np.pi, length + 1)
wave = np.sin(t)

input_seq = wave[:-1].reshape(-1, 1)
target_seq = wave[1:].reshape(-1, 1)

def fitness_function(rnn_network):
    """Evaluate RNN on sine wave prediction."""
    predictions = rnn_network.forward_sequence(input_seq)
    mse = np.mean((predictions - target_seq) ** 2)
    return 1.0 / (1.0 + mse * 100)

result = train_rnn_network(
    fitness_function=fitness_function,
    network_shape=[1, 12, 1],  # [input, hidden, output]
    activation_function='tanh',
    output_activation_function='linear',
    population_size=100,
    generations=200,
    plot_training_history=True
)

# Test the evolved RNN
best_rnn = result['best_network']
predictions = best_rnn.forward_sequence(input_seq)
test_mse = np.mean((predictions - target_seq) ** 2)

print(f"Best fitness: {result['best_fitness']:.4f}")
print(f"Test MSE: {test_mse:.6f}")
print(f"RNN architecture: {result['network_shape'][0]}->{result['network_shape'][1]}->{result['network_shape'][2]}")

# Plot results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(target_seq, label='True sine wave', linewidth=2)
plt.plot(predictions, label='RNN predictions', linestyle='--', alpha=0.8)
plt.xlabel('Time step')
plt.ylabel('Value')
plt.title('RNN Sine Wave Prediction')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(predictions - target_seq, color='red', alpha=0.7)
plt.xlabel('Time step')
plt.ylabel('Error')
plt.title('Prediction Error')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()