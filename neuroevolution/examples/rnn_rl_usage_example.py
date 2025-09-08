"""
RNN RL-style usage example.

Demonstrates how to use RNN with forward_single() for reinforcement learning.
"""
import numpy as np
import matplotlib.pyplot as plt
from neuroevolution import train_rnn_network

# Simple sequence: [0, 1, 2, 3, 4, ...]
sequence_length = 20
input_seq = np.arange(sequence_length).reshape(-1, 1)
target_seq = np.arange(1, sequence_length + 1).reshape(-1, 1)

def fitness_function(rnn_network):
    """Evaluate RNN using RL-style loop with forward_single()."""
    rnn_network.reset_hidden_state()
    
    predictions = []
    for i in range(sequence_length):
        current_input = np.array([i])
        prediction = rnn_network.forward_single(current_input)
        predictions.append(prediction[0])
    
    predictions = np.array(predictions)
    mse = np.mean((predictions - target_seq.flatten()) ** 2)
    return 1.0 / (1.0 + mse)

result = train_rnn_network(
    fitness_function=fitness_function,
    network_shape=[1, 8, 1],  # [input, hidden, output]
    activation_function='tanh',
    output_activation_function='linear',
    population_size=500,
    generations=1000,
    plot_training_history=True
)

# Demonstrate RL-style usage
best_rnn = result['best_network']
best_rnn.reset_hidden_state()

print("RL-style step-by-step prediction:")
rl_inputs = []
rl_predictions = []
rl_expected = []

for i in range(10):
    current_input = np.array([i])
    prediction = best_rnn.forward_single(current_input)
    expected = i + 1
    
    rl_inputs.append(i)
    rl_predictions.append(prediction[0])
    rl_expected.append(expected)
    
    if i < 5:
        print(f"Step {i}: Input={i} -> Prediction={prediction[0]:.2f} (Expected={expected})")

print(f"\nBest fitness: {result['best_fitness']:.4f}")

# Plot RL-style results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(rl_expected, label='Expected sequence', linewidth=2, marker='o')
plt.plot(rl_predictions, label='RNN predictions', linestyle='--', alpha=0.8, marker='x')
plt.xlabel('Step')
plt.ylabel('Value')
plt.title('RL-style Step-by-Step Prediction')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(np.array(rl_predictions) - np.array(rl_expected), color='red', alpha=0.7, marker='o')
plt.xlabel('Step')
plt.ylabel('Error')
plt.title('Step-by-Step Error')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()