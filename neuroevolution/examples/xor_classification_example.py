"""
XOR Classification Example using Neuroevolution.

This example demonstrates solving the classic XOR problem using neuroevolution.
XOR is a non-linearly separable problem that requires a neural network with 
at least one hidden layer. This showcases the power of evolutionary approaches
for training neural networks on classification tasks.

Key features demonstrated:
- Binary classification task
- Non-linear problem solving
- Network save/load functionality
- Performance evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
from neuroevolution import train_network
from neuroevolution.src.save_load_networks import save_network, load_network

# XOR truth table
X_train = np.array([
    [0, 0],
    [0, 1], 
    [1, 0],
    [1, 1]
])

y_train = np.array([
    [0],  # 0 XOR 0 = 0
    [1],  # 0 XOR 1 = 1
    [1],  # 1 XOR 0 = 1
    [0]   # 1 XOR 1 = 0
])

def fitness_function(network):
    """
    Evaluate network on XOR classification task.
    
    Uses sigmoid output and binary cross-entropy like loss for classification.
    Returns higher fitness for better classification accuracy.
    """
    total_fitness = 0
    
    for i in range(len(X_train)):
        # Forward pass
        prediction = network.feedforward(X_train[i].reshape(1, -1))
        predicted_prob = prediction[0, 0]  # Sigmoid output (0-1)
        
        # Binary classification fitness based on prediction confidence
        target = y_train[i, 0]
        
        if target == 1:
            # For target=1, we want high predicted probability
            fitness_contribution = predicted_prob
        else:
            # For target=0, we want low predicted probability  
            fitness_contribution = 1 - predicted_prob
            
        total_fitness += fitness_contribution
    
    # Bonus for perfect classification
    accuracy = calculate_accuracy(network)
    if accuracy == 1.0:
        total_fitness += 10  # Perfect classification bonus
        
    return total_fitness

def calculate_accuracy(network):
    """Calculate classification accuracy on XOR dataset."""
    correct = 0
    
    for i in range(len(X_train)):
        prediction = network.feedforward(X_train[i].reshape(1, -1))
        predicted_class = 1 if prediction[0, 0] > 0.5 else 0
        
        if predicted_class == y_train[i, 0]:
            correct += 1
            
    return correct / len(X_train)

def test_network(network, verbose=True):
    """Test network on all XOR combinations and print results."""
    if verbose:
        print("\\nXOR Network Test Results:")
        print("Input  | Target | Prediction | Correct")
        print("-------|--------|------------|--------")
    
    accuracy = calculate_accuracy(network)
    
    for i in range(len(X_train)):
        prediction = network.feedforward(X_train[i].reshape(1, -1))
        predicted_prob = prediction[0, 0]
        predicted_class = 1 if predicted_prob > 0.5 else 0
        target = y_train[i, 0]
        correct = "✓" if predicted_class == target else "✗"
        
        if verbose:
            print(f"{X_train[i]}  |   {target}    |   {predicted_prob:.3f}    |   {correct}")
    
    if verbose:
        print(f"\\nOverall Accuracy: {accuracy:.1%}")
    
    return accuracy

if __name__ == "__main__":
    print("Training Neural Network to solve XOR problem...")
    print("XOR Truth Table:")
    print("0 XOR 0 = 0")
    print("0 XOR 1 = 1") 
    print("1 XOR 0 = 1")
    print("1 XOR 1 = 0")
    print("\\n" + "="*50)
    
    # Train the network
    result = train_network(
        fitness_function=fitness_function,
        network_shape=[2, 8, 1],  # 2 inputs, 8 hidden neurons, 1 output
        activation_function='tanh',  # Hidden layer activation
        output_activation_function='sigmoid',  # Output activation for binary classification
        population_size=500,
        generations=200,
        crossover_rate=0.7,
        mutation_rate=0.1,
        selection_method='tournament',
        tournament_k=3
    )
    
    # Get the best network
    best_network = result['best_network']
    best_fitness = result['best_fitness']
    
    print(f"\\nTraining completed!")
    print(f"Best fitness achieved: {best_fitness:.3f}")
    print(f"Network shape: {result['network_shape']}")
    print(f"Total parameters optimized: {result['total_parameters']}")
    
    # Test the trained network
    final_accuracy = test_network(best_network)
    
    # Save the trained network
    save_network(best_network, 'xor_network.pkl')
    print(f"\\nTrained network saved as 'xor_network.pkl'")
    
    # Demonstrate loading the network
    print("\\nTesting save/load functionality...")
    loaded_network = load_network('xor_network.pkl')
    
    if loaded_network:
        loaded_accuracy = test_network(loaded_network, verbose=False)
        print(f"Loaded network accuracy: {loaded_accuracy:.1%}")
        
        if loaded_accuracy == final_accuracy:
            print("✓ Save/load functionality working perfectly!")
        else:
            print("✗ Save/load issue detected")
    
    # Plot fitness evolution if available
    if 'best_fitnesses' in result:
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(result['best_fitnesses'], label='Best Fitness', color='green', linewidth=2)
        plt.plot(result['mean_fitnesses'], label='Mean Fitness', color='blue', alpha=0.7)
        plt.xlabel('Generation')
        plt.ylabel('Fitness')
        plt.title('Fitness Evolution - XOR Problem')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot XOR decision surface
        plt.subplot(1, 2, 2)
        
        # Create a grid to visualize decision boundary
        x_min, x_max = -0.5, 1.5
        y_min, y_max = -0.5, 1.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                            np.linspace(y_min, y_max, 100))
        
        # Get predictions for the grid
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        predictions = np.array([best_network.feedforward(point.reshape(1, -1))[0, 0] 
                               for point in grid_points])
        predictions = predictions.reshape(xx.shape)
        
        # Plot decision surface
        plt.contourf(xx, yy, predictions, levels=50, alpha=0.8, cmap='RdYlBu')
        plt.colorbar(label='Output Probability')
        
        # Plot XOR data points
        colors = ['red', 'blue']
        for i in range(len(X_train)):
            plt.scatter(X_train[i, 0], X_train[i, 1], 
                       c=colors[int(y_train[i, 0])], 
                       s=200, 
                       edgecolor='black',
                       linewidth=2,
                       label=f'XOR={int(y_train[i, 0])}' if i < 2 else "")
        
        plt.xlabel('Input 1')
        plt.ylabel('Input 2') 
        plt.title('XOR Decision Surface')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("\\n📊 Fitness evolution and decision surface plots displayed!")
    
    print(f"\\n🎉 XOR example completed successfully!")
    if final_accuracy == 1.0:
        print("🏆 Perfect XOR classification achieved!")
    else:
        print(f"📈 Achieved {final_accuracy:.1%} accuracy on XOR problem")
