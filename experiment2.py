import numpy as np
import os
import matplotlib.pyplot as plt
from self_modelling import modular_problem, relax, random_state, random_problem, energy
import globals
from globals import reseed



def experiment2(
        n_relax = 1000,    
        prob_pos = 0.8,  
        n_modules = 30,
        module_size = 5,
        n_trials = 100,
        intra = 1.0,
        inter = 0.01,
        modules = False,
    ):
    # Determine problem size (write through to shared globals so self_modelling sees it)
    globals.N = n_modules * module_size if modules else globals.N
    N = globals.N

    relax_len = 10 * N 

    # Configure the learning rate
    delta = 0.00025 if modules else 0.001
    delta /= (10 * N)

    wins_for_learning = 0
    tie_for_learning = 0
    lossess_for_learning = 0
    track_nolearn = None
    track_learn = None





    
    """!-----------Run Learning Non-learning Comparison-----------!"""    

    for trial in range(n_trials):

        # Load alpha with modular interaction matrix or regular
        if modules:
            alpha = modular_problem(n_modules, module_size, intra = intra, inter = inter, prob_pos = prob_pos) 
        else:
            alpha = random_problem(prob_pos = prob_pos)


        # Same random initial conditions & update order used for both runs
        initial_states = [random_state() for _ in range(n_relax)] 
        
        # Snapshot the RNG state so both runs see identical update orders too
        RNG_state = globals.RNG.bit_generator.state


        # Initialise important variables
        energies_nolearn = []
        energies_learn = []
        W_learn = alpha.copy()
        W_nolearn = alpha.copy()

        
        # !--- Run without learning ---!     
        for s0 in initial_states:
            s = s0.copy()
            W_nolearn, s, _ = relax(s, W_nolearn, n_updates = relax_len, alpha = alpha, delta = 0.0, record = False)
            E = energy(s, alpha)
            energies_nolearn.append(E)

        best_no_learn = min(energies_nolearn)


        # !--- Run with learning (replay identical random draws) ---!
        if globals.STATIC_UPDATES:
            globals.RNG.bit_generator.state = RNG_state

        for s0 in initial_states:
            s = s0.copy()
            W_learn, s, _ = relax(s, W_learn, n_updates = relax_len, alpha = alpha, delta = delta, record = False)
            E = energy(s, alpha)
            energies_learn.append(E)

        best_with_learn = min(energies_learn)


        if best_with_learn < best_no_learn:
            wins_for_learning += 1

        elif best_with_learn == best_no_learn:
            tie_for_learning += 1
        
        else:
            lossess_for_learning += 1


        if trial == 0:
            track_nolearn = energies_nolearn
            track_learn = energies_learn






    """!-----------Plotting the Results-----------!""" 

    # Create linestyles to cycle through
    update_subtitle = "with replacement" if globals.UPDATE_WITH_REPLACEMENT else "without replacement"
    
    folder = globals.FIGURE_FOLDER or '.'
    os.makedirs(folder, exist_ok=True)


    # !--- plot: reproduces Fig. 3 style for one example trial ---!
    fig, axes = plt.subplots(figsize=(11, 8))
    axes.plot(track_nolearn, '.', color='tab:blue', label='without learning', ms=4)
    axes.plot(np.arange(len(track_nolearn), len(track_nolearn) + len(track_learn)), track_learn, '.', color='tab:red', label='with learning', ms=4)
    axes.axvline(len(track_nolearn), color='k', lw=0.8, ls='--')    
    axes.axhline(min(track_nolearn), color='tab:blue', lw=0.8, ls='--', label='best found without learning')
    axes.axhline(min(track_learn), color='tab:red', lw=0.8, ls='dotted', label='best found with learning')
    axes.set_xlabel('Relaxation')
    axes.set_ylabel('True energy of attractor reached')
    axes.set_title(f'Self-modelling on a modular problem N={N} (updating {update_subtitle})')
    axes.legend()

    # Add text to botton of the figure for learn-no-learn statistics
    fig.text(0.5, 0.075, f"Learning found a strictly lower energy than plain relaxation in: {wins_for_learning}/{n_trials} trials", ha='center', va='bottom', fontsize=9)
    fig.text(0.5, 0.045, f"Learning found an equal energy to plain relaxation in: {tie_for_learning}/{n_trials} trials", ha='center', va='bottom', fontsize=9)
    fig.text(0.5, 0.015, f"Learning found a strictly greater energy than plain relaxation in: {lossess_for_learning}/{n_trials} trials", ha='center', va='bottom', fontsize=9)

    fig.tight_layout(rect=[0, 0.12, 1, 1])  # reserve bottom 12% of figure for the text block
    fig.savefig(f'{folder}/Figure2A.png', dpi=140)
    plt.close()









if __name__ == "__main__":
    globals.N = 100

    
    def experiment2_():
        experiment2(
            n_relax = 1000,    
            prob_pos = 0.8,  
            n_modules = 30,
            module_size = 5,
            n_trials = 100,
            intra = 1.0,
            inter = 0.01,
            modules = True,
        )

    

    """Experiment 2A - Updates sample nodes with replacement"""

    # Confugre global variables for experiment 2A
    globals.STATIC_UPDATES = True
    globals.UPDATE_WITH_REPLACEMENT = True


    # Re-seed the default for the experiment 
    reseed()

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment2A"

    # Run the experiment
    experiment2_()







    
    """Experiment 2B - Updates sample nodes without replacement"""

    # Confugre global variables for experiment 2A
    globals.STATIC_UPDATES = True
    globals.UPDATE_WITH_REPLACEMENT = False


    # Re-seed the default for the experiment 
    reseed()

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment2B"

    # Run the experiment
    experiment2_()