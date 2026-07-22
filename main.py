from hopf import Hopfield
import numpy as np
import argparse

def test_case(target: str):
    if (target == "banana"):
        """
        Test Case 1
        Uncomment code below
        """
        # TEST CASE 1
        # Create a noisy input (e.g., a corrupted Banana with one flipped sign)
        noisy_banana = np.array([1, -1, -1, -1])

        # Run the retrieval loop for 500 steps
        reconstructed_memory, neuron_state_history, network_energy_history, neuron_output_history, steps = network.predict(noisy_banana, steps=500)
        network.analyse_state(neuron_state_history, steps)
        network.analyse_output(neuron_output_history, steps)
        network.analyse_energy(network_energy_history)

        print("Noisy Input (Banana Corrupted):", noisy_banana)
        print("Reconstructed Output (Target Banana):", np.round(reconstructed_memory))
    
    if (target == "apple"):
        """
        Test Case 2
        Uncomment code below
        """
        # TEST CASE 2
        # Create a noisy input (e.g., a corrupted Apple with one flipped sign)
        noisy_apple = np.array([-1, -1, 1, -1])

        # Run the retrieval loop for 500 steps
        reconstructed_memory, neuron_state_history, network_energy_history, neuron_output_history, steps = network.predict(noisy_apple, steps=500)
        network.analyse_state(neuron_state_history, steps)
        network.analyse_output(neuron_output_history, steps)
        network.analyse_energy(network_energy_history)

        print("Noisy Input (Apple Corrupted):", noisy_apple)
        print("Reconstructed Output (Target Apple):", np.round(reconstructed_memory))



if __name__=='__main__':
    
    Hopf = Hopfield(num_neuron=4, delta_T=0.01, T=1e-6)

    # Create a network for 4 neurons
    # (Let's use delta_T = 0.01 and T = 0.1 for sharp activation limits)
    network = Hopfield(num_neuron=4, delta_T=0.01, T=0.1)

    # Define target memories: Banana and Apple from Slide 7
    banana = np.array([1, 1, -1, -1])
    apple  = np.array([-1, -1, 1, 1])
    # Train the network connections
    network.embedded_memories([banana, apple])      

    parser = argparse.ArgumentParser(description ='Enter fruit input')
    parser.add_argument('--fruit', type=str, choices=['banana', 'apple'], required=True)
    args = parser.parse_args()   

    test_case(args.fruit)   