import numpy as np
import matplotlib.pyplot as plt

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

    def predict(self, initial_state,steps):
        current_state = np.array(initial_state,dtype=float)

        for step in range(steps):
            dx_dt = self.update_dynamics(current_state)
            current_state = current_state + self.delta_T* (dx_dt)
        
        return self.signal_func(current_state)