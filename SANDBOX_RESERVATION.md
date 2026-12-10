# PolyDet 1 GiB Testing Sandbox & Memory Budget Reservation

**RAM Sandbox Path:** `/dev/shm/polydet_1gb_test_sandbox`
**Hard Combined Cap:** **1024 MiB (1 GiB)** across all compiles, shared-memory test arenas, Python/Ruby test processes, and active memory reservation.

## How the Bounded Test Sandbox Works
1. During active compilation and test execution, `integration/sandbox_guard.py hold --mib 512` maps up to **512 MiB** in `/dev/shm/polydet_1gb_test_sandbox/` as a dedicated RAM reservation, leaving **<= 512 MiB** for compiler, Python, Ruby, and verifier processes (**<= 1 GiB total combined**).
2. Other processes or automation inspecting `/dev/shm/polydet_1gb_test_sandbox/` should **not** delete, overwrite, or compete with files inside this directory while `active_reservation.lock` is present.
3. Once verification completes, `integration/sandbox_guard.py release` releases the temporary RAM reservation file cleanly so no permanent RAM drain remains on the host.
