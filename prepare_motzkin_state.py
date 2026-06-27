"""Reports transpiled resources for exact 2-colored Motzkin state circuits."""

from src_principled_1.colored_motzkin_prep_ancilla import prepare_motzkin_state_info

def main():
    """Prepares exact circuits for a local range of chain lengths and prints resource counts."""
    ns = range(1, 11)
    verify = False

    for n in ns:
        info = prepare_motzkin_state_info(n, verify)
        print(f"N={n}: CX={info["cx"]}, depth={info["depth"]}")


if __name__ == "__main__":
    main()
