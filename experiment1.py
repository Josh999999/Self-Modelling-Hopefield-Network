import numpy as np
import os
import matplotlib.pyplot as plt
from self_modelling import random_problem, modular_problem, random_state, relax, energy
import globals
from globals import DEFAULT_SEED, reseed



def experiment1(
        n_relax = 1000,    
        prob_pos = 0.5,
        n_modules = 30,
        module_size = 5,
        intra = 1.0,
        inter = 0.01,
        modules = False
    ):
    # Determine problem size (write through to shared globals so self_modelling sees it)
    globals.N = n_modules * module_size if modules else globals.N
    N = globals.N

    relax_len = 10 * N 

    # Configure the learning rate
    delta = 0.00025 if modules else 0.001
    delta /= (10 * N)

    




    """!-----------Run Learning Non-learning Comparison-----------!"""    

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
    W_learn = alpha.copy()
    W_nolearn = alpha.copy()
    energies_nolearn = []
    energies_learn = []


    # !--- Run without learning ---!
    for state in initial_states:
        W_nolearn, state, _ = relax(state.copy(), W_nolearn, n_updates = relax_len, alpha = alpha, delta = 0.0, record = False)
        E = energy(state, alpha)
        energies_nolearn.append(E)


    # !--- Run with learning (replay identical random draws) ---!
    if globals.STATIC_UPDATES:
        globals.RNG.bit_generator.state = RNG_state

    W_learn = alpha.copy()

    for s0 in initial_states:
        state = s0.copy()
        W_learn, state, _ = relax(state, W_learn, n_updates = relax_len, alpha = alpha, delta = delta, record = False)
        E = energy(state, alpha)
        energies_learn.append(E)






    """!-----------Load Trajectories-----------!"""
    # Get the trajectories for the plots
    energies_before_learning = []
    energies_after_learning = []

    initial_states = [random_state() for _ in range(10)]

    # Snapshot the RNG state so both runs see identical update orders too
    RNG_state = globals.RNG.bit_generator.state


    for state in initial_states:

        # Relax both models
        _, _, update_energies = relax(state.copy(), W_nolearn, n_updates = relax_len, alpha = alpha, delta = 0.0, record = True)

        # Log results
        energies_before_learning.append(update_energies)
    

    # !--- Run with learning (replay identical random draws) ---!
    if globals.STATIC_UPDATES:
        globals.RNG.bit_generator.state = RNG_state


    for state in initial_states:

        # Relax both models
        _, _, update_energies = relax(state.copy(), W_learn, n_updates = relax_len, alpha = alpha, delta = 0.0, record = True)

        # Log results
        energies_after_learning.append(update_energies)






    """!-----------Plotting the Results-----------!""" 

    # Create linestyles to cycle through
    linestyles = ['dotted', '-', '--', 'dashdot', 'solid', ':']
    update_subtitle = "with replacement" if globals.UPDATE_WITH_REPLACEMENT else "without replacement"
    
    folder = globals.FIGURE_FOLDER or '.'
    os.makedirs(folder, exist_ok=True)



    # !--- plot: reproduces Fig. 2a style ---!
    fig, axes = plt.subplots(figsize=(10, 4.5))

    # Plot each trajectory
    for t in range(0, len(energies_before_learning)):
        ls = t % len(linestyles)
        axes.plot(energies_before_learning[t], color='0.2', linewidth=0.9, linestyle = linestyles[ls])

    axes.set_xlabel(f'State updates {update_subtitle}')
    axes.set_ylabel('Energy')
    axes.set_title('Energy over updates (Non-Learning Model)')

    axes.spines['top'].set_visible(True)
    axes.spines['right'].set_visible(True)

    fig.suptitle(f'Self-modelling on a random constraint problem (N={N})')
    fig.tight_layout()
    fig.savefig(f'{folder}/Figure2A.png', dpi=140)
    plt.close()




    # !--- plot: reproduces Fig. 2b style ---!
    fig, axes = plt.subplots(figsize=(10, 4.5))

    # Plot each trajectory
    for t in range(0, len(energies_after_learning)):
        ls = t % len(linestyles)
        axes.plot(energies_after_learning[t], color='0.2', linewidth=0.9, linestyle = linestyles[ls])

    axes.set_xlabel(f'State updates {update_subtitle}')
    axes.set_ylabel('Energy')
    axes.set_title('Energy over updates (Learning Model)')

    axes.spines['top'].set_visible(True)
    axes.spines['right'].set_visible(True)

    fig.suptitle(f'Self-modelling on a random constraint problem (N={N})')
    fig.tight_layout()
    fig.savefig(f'{folder}/Figure2B.png', dpi=140)
    plt.close()




    # !--- plot: reproduces Fig. 2c style ---!
    fig, axes = plt.subplots(figsize=(11, 4.2))

    axes.plot(energies_nolearn, '.', color='tab:blue', label='without learning', ms=4)
    axes.plot(np.arange(len(energies_nolearn), len(energies_nolearn) + len(energies_learn)), energies_learn, '.', color='tab:red', label='with learning', ms=4)
    axes.axvline(len(energies_nolearn), color='k', lw=0.8, ls='--')    
    axes.axhline(min(energies_nolearn), color='tab:blue', lw=0.8, ls='--', label='best found without learning')
    axes.axhline(min(energies_learn), color='tab:red', lw=0.8, ls='dotted', label='best found with learning')
    axes.set_xlabel('Relaxation')
    axes.set_ylabel('True energy of attractor reached')
    axes.set_title(f'Attractor energy over successive relaxations (updating {update_subtitle})')
    axes.legend()

    fig.suptitle(f'Self-modelling on a random constraint problem (N={N})')
    fig.tight_layout()
    fig.savefig(f'{folder}/Figure2C.png', dpi=140)
    plt.close()




    # !--- plot: reproduces Fig. 2d style ---!
    fig, axes = plt.subplots(figsize=(11, 4.2))

    axes.hist(energies_nolearn, bins=30, alpha=0.6, label='before learning', color='tab:blue')
    axes.hist(energies_learn, bins=30, alpha=0.6, label='after learning', color='tab:red')
    axes.set_xlabel('Energy')
    axes.set_ylabel('Frequency')
    axes.set_title(f'Histogram of attractor energies (updating {update_subtitle})')
    axes.legend()

    fig.suptitle(f'Self-modelling on a random constraint problem (N={N})')
    fig.tight_layout()
    fig.savefig(f'{folder}/Figure2D.png', dpi=140)
    plt.close()










if __name__ == "__main__":
    globals.N = 100

    
    def experiment1_():
        experiment1(
            n_relax = 1000,    
            prob_pos = 0.5,  
            modules = False,
        )


    """Experiment 1A - Updates sample nodes with replacement"""

    # Confugre global variables for experiment 1A
    globals.STATIC_UPDATES = True
    globals.UPDATE_WITH_REPLACEMENT = True


    # We perform three runs of each experiment so we get reliable results for comparison

    # !--- Run 1 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 1)

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment1A_run1"

    # Run the experiment
    experiment1_()



    # !--- Run 2 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 2)

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment1A_run2"

    # Run the experiment
    experiment1_()



    # !--- Run 3 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 3)

    # Inital Experiment (experiment 1) with multiple trials - random updates
    globals.FIGURE_FOLDER = "Experiment1A_run3"

    # Run the experiment
    experiment1_()





    
    """Experiment 1B - Updates sample nodes without replacement"""

    # Confugre global variables for experiment 1B
    globals.STATIC_UPDATES = True
    globals.UPDATE_WITH_REPLACEMENT = False


    # We perform three runs of each experiment so we get reliable results for comparison

    # !--- Run 1 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 1)

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment1B_run1"

    # Run the experiment
    experiment1_()



    # !--- Run 2 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 2)

    # Change output folder
    globals.FIGURE_FOLDER = "Experiment1B_run2"

    # Run the experiment
    experiment1_()



    # !--- Run 3 ---!

    # Re-seed for the new run
    reseed(seed = DEFAULT_SEED + 3)

    # Inital Experiment (experiment 1) with multiple trials - random updates
    globals.FIGURE_FOLDER = "Experiment1B_run3"

    # Run the experiment
    experiment1_()