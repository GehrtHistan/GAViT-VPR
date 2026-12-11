
import numpy as np


# ==================================================
# 1. MAE / DINOv2 GeoConsistency
# ==================================================

def get_neighbors(idx, grid_h, grid_w, mode="4"):
    row, col = divmod(int(idx), grid_w)

    offsets = [
        (-1, 0), (1, 0),
        (0, -1), (0, 1)
    ]

    if mode == "8":
        offsets += [
            (-1, -1), (-1, 1),
            (1, -1), (1, 1)
        ]

    neighbors = set()

    for dr, dc in offsets:
        nr, nc = row + dr, col + dc

        if 0 <= nr < grid_h and 0 <= nc < grid_w:
            neighbors.add(nr * grid_w + nc)

    return neighbors


def compute_gc_mae(q_idx, r_idx, grid_h, grid_w, mode="4"):
    q_idx = np.asarray(q_idx)
    r_idx = np.asarray(r_idx)

    K = len(q_idx)

    q_g2l = {q_idx[i]: i for i in range(K)}
    r_g2l = {r_idx[i]: i for i in range(K)}

    preserved = 0
    total = 0

    for i in range(K):
        qg = q_idx[i]
        rg = r_idx[i]

        Nq = [
            q_g2l[n]
            for n in get_neighbors(qg, grid_h, grid_w, mode)
            if n in q_g2l
        ]

        if len(Nq) == 0:
            continue

        Nr = {
            n
            for n in get_neighbors(rg, grid_h, grid_w, mode)
            if n in r_g2l
        }

        mapped = {r_idx[j] for j in Nq}

        preserved += len(mapped & Nr)
        total += len(Nq)

    return preserved / (total + 1e-8), total, preserved


# ==================================================
# 2. Swin GeoConsistency
# ==================================================

def compute_gc_swin(q_idx, r_idx, grid_h, grid_w, mode="4"):
    q_idx = np.asarray(q_idx).tolist()
    r_idx = np.asarray(r_idx).tolist()

    q2r = dict(zip(q_idx, r_idx))

    offsets = [
        (-1, 0), (1, 0),
        (0, -1), (0, 1)
    ]

    if mode == "8":
        offsets += [
            (-1, -1), (-1, 1),
            (1, -1), (1, 1)
        ]
    elif mode != "4":
        raise ValueError(mode)

    total = 0
    preserved = 0

    for q in q_idx:
        r0, c0 = divmod(q, grid_w)

        for dr, dc in offsets:
            r1, c1 = r0 + dr, c0 + dc

            if 0 <= r1 < grid_h and 0 <= c1 < grid_w:
                qn = r1 * grid_w + c1

                if qn in q2r:
                    total += 1

                    rq = q2r[q]
                    rqn = q2r[qn]

                    rr0, rc0 = divmod(rq, grid_w)
                    rr1, rc1 = divmod(rqn, grid_w)

                    if (
                        abs(rr0 - rr1) <= abs(dr)
                        and abs(rc0 - rc1) <= abs(dc)
                    ):
                        preserved += 1

    ratio = preserved / total if total > 0 else 0.0

    return ratio, total, preserved


# ==================================================
# 3. Basic sanity checks
# ==================================================

if __name__ == "__main__":

    grid_h = 15
    grid_w = 20

    q_idx = np.array([21, 22, 41, 42])

    test_cases = {
        "Identity": np.array([21, 22, 41, 42]),
        "Translation": np.array([63, 64, 83, 84]),
        "Rotation 90 deg": np.array([22, 42, 21, 41]),
        "Disconnected": np.array([0, 10, 200, 299])
    }

    print("=" * 60)
    print("GeoConsistency Basic Sanity Checks")
    print("=" * 60)

    for name, r_idx in test_cases.items():

        print("\nTest:", name)

        for mode in ["4", "8"]:

            mae, total_m, pres_m = compute_gc_mae(
                q_idx, r_idx, grid_h, grid_w, mode
            )

            swin, total_s, pres_s = compute_gc_swin(
                q_idx, r_idx, grid_h, grid_w, mode
            )

            print(
                f"  {mode}-neighbor | "
                f"MAE/DINOv2: {mae:.4f} "
                f"({pres_m}/{total_m}) | "
                f"Swin: {swin:.4f} "
                f"({pres_s}/{total_s})"
            )

    print("\nBasic checks completed.")
