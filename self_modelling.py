import numpy as np
import globals




def random_problem(prob_pos=0.5):    
    W = globals.RNG.choice([-1.0, 1.0], size=(globals.N, globals.N), p=[1 - prob_pos, prob_pos])
    W = np.triu(W, k=1)
    W = W + W.T

    np.fill_diagonal(W, 0.0)


    return W




def modular_problem(n_modules = 30, module_size = 5, intra = 1.0, inter = 0.01, prob_pos = 0.8):
    N_ = n_modules * module_size
    module_of = np.repeat(np.arange(n_modules), module_size)
    same_module = module_of[:, None] == module_of[None, :]

    signs = globals.RNG.choice([-1.0, 1.0], size=(N_, N_), p=[1 - prob_pos, prob_pos])
    signs = np.triu(signs, k=1)
    signs = signs + signs.T

    magnitude = np.where(same_module, intra, inter)
    np.fill_diagonal(magnitude, 0.0)

    W = signs * magnitude


    return W




def energy(state, W):

    return -state @ (W @ state) * 0.5




def update_units(U: int = 100, replacement: bool = True) -> np.ndarray[int]:
    update_units = None


    N = globals.N
    if replacement:
        update_units = globals.RNG.integers(N, size = U)
    else:
        S = U // N
        R = U % N

        update_units = np.array([], dtype = int)

        for _ in range(0, S):
            update_set = globals.RNG.permutation(N)             # full sweep, each unit once
            update_units = np.concatenate((update_units, update_set), axis = 0)

        update_endpoint_set = globals.RNG.permutation(N)[:R]    # partial sweep for remainder
        update_units = np.concatenate((update_units, update_endpoint_set), axis = 0)
    

    return update_units




def relax(state, W, n_updates, alpha, delta = 0.0, record = False):
    diag = np.diag_indices(globals.N)

    units = update_units(U = n_updates, replacement = globals.UPDATE_WITH_REPLACEMENT)

    update_energies = []
    pending = 0                      # updates accrued since the last flush


    def flush():
        nonlocal pending

        if pending:
            add = (delta * pending) * np.outer(state, state)
            add[diag] = 0.0
            W[:] += add
            pending = 0


    for uindx in units:
        h = W[uindx, :] @ state + delta * pending * state[uindx] * (globals.N - 1)
        new = 1.0 if h > 0 else (-1.0 if h < 0 else state[uindx])


        if delta and new != state[uindx]:
            flush()        


        state[uindx] = new


        if delta:
            pending += 1


        if record:
            E = energy(state, alpha)
            update_energies.append(E)


    if delta:
        flush()


    return W, state, np.array(update_energies)




def random_state():


    return globals.RNG.choice([-1.0, 1.0], size=globals.N)