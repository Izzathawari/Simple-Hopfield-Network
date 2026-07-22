import numpy as np
import matplotlib.pyplot as plt
import os

class Hopfield:

    def __init__(self, num_neuron, delta_T, T):
        
        self.num_neuron = num_neuron
        self.weight = np.zeros((num_neuron, num_neuron)) #Initiate empty weight
        self.delta_T = delta_T
        self.T = T
 
    def embedded_memories (self, pattern):

        self.weight = np.zeros((self.num_neuron, self.num_neuron)) #Initiate empty weight
        final_weight = 0

        for u in pattern:
            
            self.weight += np.outer(u,u) 
        
        np.fill_diagonal(self.weight,0)
        return self.weight
    
    def signal_func(self,state):
        return (2/(1+ np.exp(-state/self.T)))-1
    
    def update_dynamics (self, state):

        output_y = self.signal_func(state)
        change_state = -state + np.dot(self.weight, output_y)
        return change_state

    def predict(self, initial_state, steps):
        current_state = np.array(initial_state, dtype=float)
        state_history = []
        energy_history = []
        output_history = []  # 1. Create a list for y history

        for step in range(steps):
            y = self.signal_func(current_state)
            energy = self.energy_func(y)

            # Record metrics
            output_history.append(y.copy())  # 2. Store the current y outputs
            energy_history.append(energy)
            state_history.append(current_state.copy())
            
            # Dynamics update
            dx_dt = self.update_dynamics(current_state)
            current_state = current_state + self.delta_T * dx_dt

        state_history = np.array(state_history, dtype=float)    
        energy_history = np.array(energy_history, dtype=float)
        output_history = np.array(output_history, dtype=float)  # Convert to array
        
        # 3. Return output_history as well
        return self.signal_func(current_state), state_history, energy_history, output_history, steps
    
    def analyse_state (self, state_history, steps):

        plt.figure(figsize=(10,6))
        for neuron in range(self.num_neuron):
            plt.plot(state_history[:,neuron], label=f"Neuron {neuron+1}", linewidth=5)
        
        plt.xlabel("$Time Step$", fontsize= 18)
        plt.ylabel("$Neuron State$", fontsize=18)
        plt.legend()

        filename = "result/neuron_state.jpg"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig("neuron_state.jpg")
        plt.close()

    
    def energy_func(self, y):

        energy = -0.5 * np.dot(y,np.dot(self.weight, y))
        return energy
    
    def analyse_energy(self, energy_history):

        plt.figure(figsize=(10,6))
        plt.plot(energy_history, label="Total Network Energy", color="purple", linewidth=5)
        
        plt.xlabel("$Time Step$", fontsize= 18)
        plt.ylabel("$Energy History$", fontsize=18)
        plt.legend()

        filename = "result/energy_func.jpg"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig("energy_func.jpg")
        plt.close()
        
    def analyse_output(self, output_history, steps):
        plt.figure(figsize=(10, 6))
        
        for neuron in range(self.num_neuron):
            # Highlight Neuron 2 if you want to see the overlap clearly!
            if neuron == 2:
                plt.plot(output_history[:, neuron], label=f"Neuron {neuron+1}", linestyle="--", linewidth=3)
            else:
                plt.plot(output_history[:, neuron], label=f"Neuron {neuron+1}", linewidth=2)
        
        plt.xlabel("Time Step", fontsize=18)
        plt.ylabel("Neuron Output (y)", fontsize=18)
        plt.title("Neuron Output State Trajectories", fontsize=16)
        
        # Set y-limits to clearly show the boundaries at 1 and -1
        plt.ylim(-1.2, 1.2) 
        plt.grid(True)
        plt.legend()

        filename = "result/neuron_output.jpg"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename)
        plt.close()
        
