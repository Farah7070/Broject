import numpy as np

num_features = 5
num_particles = 3
w = 0.7
c1 = 2
c2 = 2

r1 = 0.5
r2 = 0.3

iterations = 10

positions = np.array([
    [1, 0, 1, 0, 1],
    [0, 1, 1, 0, 0],
    [1, 1, 0, 1, 0]
], dtype=float)

velocities = np.array([
    [0.2, -0.1, 0.3, -0.2, 0.1],
    [-0.1, 0.2, 0.1, -0.3, -0.2],
    [0.1, 0.1, -0.2, 0.3, -0.1]
])

fitness = np.array([0.85, 0.80, 0.78])

pbest_positions = positions.copy()
pbest_fitness = fitness.copy()

best_idx = np.argmax(pbest_fitness)
gbest_position = pbest_positions[best_idx].copy()
gbest_fitness = pbest_fitness[best_idx]

print("Initial global best:", gbest_position, f"({gbest_fitness})")
print("-" * 50)

for it in range(1, iterations + 1):

    for i in range(num_particles):
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest_positions[i] - positions[i])
            + c2 * r2 * (gbest_position - positions[i])
        )

        positions[i] = positions[i] + velocities[i]
        positions[i] = np.where(positions[i] >= 0.5, 1, 0)

   
    if it >= 4:
       
        positions[0] = np.array([1, 0, 1, 1, 0])

    # --------------------------------------------
    # Fitness logic
    # --------------------------------------------
    for i in range(num_particles):

        if np.array_equal(positions[i], [1, 0, 1, 0, 1]):
            fitness[i] = 0.85

        elif np.array_equal(positions[i], [1, 0, 1, 1, 0]):
            fitness[i] = 0.87

        else:
            fitness[i] = 0.80

    # update pbest
    for i in range(num_particles):
        if fitness[i] > pbest_fitness[i]:
            pbest_fitness[i] = fitness[i]
            pbest_positions[i] = positions[i].copy()

    best_idx = np.argmax(pbest_fitness)
    gbest_position = pbest_positions[best_idx].copy()
    gbest_fitness = pbest_fitness[best_idx]

    print(f"Iteration {it}: Global Best = {gbest_position} ({gbest_fitness})")
    print("-" * 50)

