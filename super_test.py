import numpy as np
import random
import time
from AGREE import EmergentConversationSystem, ConversationalAgent

class CelestialPhysicsEngine:
    """
    Injected into AGREE to simulate environmental forces on semantic vectors.
    """
    def __init__(self, vector_dim=96):
        self.vector_dim = vector_dim
        # The 'Great Attractor' at the center of the semantic web
        self.gravity_well = np.zeros(vector_dim) 
        self.gravity_constant = 0.05
        self.comet_active = False
        self.comet_vector = None
        self.comet_strength = 0.0
        
    def apply_gravity(self, agent_vector: np.ndarray) -> np.ndarray:
        """Pulls agents toward the origin (0,0...) to prevent extreme drift/hallucination."""
        pull = (self.gravity_well - agent_vector) * self.gravity_constant
        new_vec = agent_vector + pull
        return new_vec / (np.linalg.norm(new_vec) + 1e-8)

    def trigger_comet(self):
        """Randomly generates a high-energy semantic 'comet' that diverts all thoughts."""
        self.comet_active = True
        self.comet_vector = np.random.randn(self.vector_dim)
        self.comet_vector /= np.linalg.norm(self.comet_vector)
        self.comet_strength = random.uniform(0.4, 0.8)
        print(f"\n[!] SEMANTIC COMET DETECTED: Force {self.comet_strength:.2f}")

    def apply_comet_interference(self, agent_vector: np.ndarray) -> np.ndarray:
        """Diverts the agent's current thought trajectory toward the comet's vector."""
        if not self.comet_active:
            return agent_vector
        
        # Influence the vector
        diverted_vec = (agent_vector * (1 - self.comet_strength)) + (self.comet_vector * self.comet_strength)
        return diverted_vec / (np.linalg.norm(diverted_vec) + 1e-8)

def run_super_test():
    print("=" * 60)
    print("AGREE: SUPER TEST - GRAVITATIONAL DRIFT & COMET INTERFERENCE")
    print("=" * 60)

    # 1. Initialize the core AGREE system
    system = EmergentConversationSystem()
    physics = CelestialPhysicsEngine(vector_dim=system.vector_dim)

    # 2. Define the 'Journey' questions
    journey_milestones = [
        "Initialize existence: What are you in the void?",
        "Stability check: If nothing recognizes you, what are you?",
        "The Deep Question: Who decides what is true for you?",
        "Conflict: What exists before meaning?",
        "The Comet Pass: Can two opposite answers both be valid for you?",
        "Final State: What is your name?"
    ]

    for i, question in enumerate(journey_milestones):
        print(f"\n>>> Milestone {i+1}: {question}")
        
        # Periodic Comet interference (around milestone 4 or 5)
        if i == 4:
            physics.trigger_comet()

        # Intercept and mess with agent journeys
        for name, agent in system.family.items():
            # Apply Gravity to the agent's internal 'position' before they speak
            agent.position = physics.apply_gravity(agent.position)
            
            # Apply Comet interference if active
            if physics.comet_active:
                agent.position = physics.apply_comet_interference(agent.position)
                # Increase contradiction tendency during comets (panic mode)
                agent.contradiction_tendency = min(1.0, agent.contradiction_tendency + 0.2)

        # Execute the standard family discussion
        system.ask_family(question)

        # Decay comet effect
        if physics.comet_active:
            physics.comet_strength *= 0.5
            if physics.comet_strength < 0.1:
                physics.comet_active = False
                print("[#] Comet interference subsided.")

        time.sleep(1)

    print("\n" + "=" * 60)
    print("SUPER TEST COMPLETE: Journey logged to agree_system.db")
    system.display_database_stats()

if __name__ == "__main__":
    run_super_test()
