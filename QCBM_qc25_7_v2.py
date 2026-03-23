#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# QCBM (Quantum Circuit Born Machine)


"""
Loto Skraceni Sistemi 
https://www.lotoss.info
ABBREVIATED LOTTO SYSTEMS
"""

# Poboljšana varijanta.
# CSV: Num1–Num7 ili 7 kolona bez hedera; prvih 5 kolona = num_positions (kao u logici kola).
# argparse, seed, bez obaveznog IPython-a; opcioni --save-circuit.
# CSV: /data/loto7hh_4584_k23.csv

from __future__ import annotations

import argparse
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit.library import TwoLocal
from qiskit_aer.primitives import Sampler
from qiskit_machine_learning.utils import algorithm_globals
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 39
_DEFAULT_CSV = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4584_k23.csv")
_DEFAULT_OUT = Path(__file__).resolve().parent / "QCBM_qc25_7_v2_out"

# kao u polaznom skriptu
min_val = [1, 2, 3, 4, 5, 6, 7]
max_val = [33, 34, 35, 36, 37, 38, 39]

num_qubits = 5
num_layers = 2
num_positions = 5


def load_seven_numbers(csv_path: Path) -> np.ndarray:
    """Matrica (n, 7) celih brojeva."""
    df_head = pd.read_csv(csv_path, nrows=1, encoding="utf-8")
    if "Num1" in df_head.columns:
        cols = [f"Num{i}" for i in range(1, 8)]
        if not all(c in df_head.columns for c in cols):
            raise ValueError(f"CSV mora imati kolone {cols}")
        df = pd.read_csv(csv_path, encoding="utf-8")
        return df[cols].to_numpy(dtype=np.int64)
    df = pd.read_csv(csv_path, header=None, encoding="utf-8")
    if df.shape[1] < 7:
        raise ValueError("Bez hedera: potrebno najmanje 7 kolona brojeva")
    return df.iloc[:, :7].to_numpy(dtype=np.int64)


def map_to_indexed_range(
    arr: np.ndarray,
    min_v: list[int],
    max_v: list[int],
) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for i in range(arr.shape[1]):
        out[:, i] = arr[:, i] - min_v[i]
        hi = max_v[i] - min_v[i]
        if not np.logical_and(out[:, i] >= 0, out[:, i] <= hi).all():
            raise ValueError(f"Kolona {i}: vrednosti van opsega za mapiranje")
    return out


def encode_position(value: int, n_q: int) -> QuantumCircuit:
    v = int(value)
    bin_full = format(v, "b")
    if len(bin_full) > n_q:
        print(
            f"Upozorenje: value={v} zahteva {len(bin_full)} bitova, "
            f"a num_qubits={n_q}. Koristim zadnjih {n_q} bita."
        )
        bin_repr = bin_full[-n_q:]
    else:
        bin_repr = bin_full.zfill(n_q)
    qc = QuantumCircuit(n_q)
    for i, bit in enumerate(reversed(bin_repr)):
        if bit == "1":
            qc.x(i)
    return qc


def variational_layer(params: np.ndarray, n_q: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_q)
    for i in range(n_q):
        qc.ry(params[i], i)
    for i in range(n_q - 1):
        qc.cx(i, i + 1)
    return qc


def qcbm_ansatz(params: np.ndarray, n_q: int, n_lay: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_q)
    for layer in range(n_lay):
        start = layer * n_q
        end = (layer + 1) * n_q
        qc.compose(variational_layer(params[start:end], n_q), inplace=True)
    return qc


def full_qcbm(
    params_list: list[np.ndarray],
    values: list[int],
    n_q: int,
    n_lay: int,
    n_pos: int,
) -> QuantumCircuit:
    total_qubits = n_q * n_pos
    qc = QuantumCircuit(total_qubits)
    for pos in range(n_pos):
        start_q = pos * n_q
        end_q = start_q + n_q
        qc_enc = encode_position(values[pos], n_q)
        qc.compose(qc_enc, qubits=range(start_q, end_q), inplace=True)
        qc_var = qcbm_ansatz(params_list[pos], n_q, n_lay)
        qc.compose(qc_var, qubits=range(start_q, end_q), inplace=True)
    qc.measure_all()
    return qc


def numbers_to_bitstring(row: np.ndarray, _n_qubits: int) -> str:
    return "".join(format(int(v) - 1, "06b") for v in row)


def bitstring_to_loto_with_7(
    bitstring_int: int,
    n_qubits: int = 5,
    num_pos: int = 5,
) -> list[int]:
    num_bits = n_qubits * num_pos
    bitstring = format(int(bitstring_int), "b").zfill(num_bits)
    main_numbers: list[int] = []
    for pos in range(num_pos):
        start = pos * n_qubits
        chunk = bitstring[start : start + n_qubits]
        val = int(chunk, 2)
        mv = min_val[pos]
        Mv = max_val[pos]
        rng = Mv - mv + 1
        mapped = (val % rng) + mv
        main_numbers.append(int(mapped))

    def find_unique(start_val: int, used_set: set[int], idx: int) -> int:
        mv = min_val[idx]
        Mv = max_val[idx]
        rng = Mv - mv + 1
        v = ((start_val - mv) % rng) + mv
        tries = 0
        while v in used_set and tries < rng:
            v = mv + ((v - mv + 1) % rng)
            tries += 1
        if v in used_set:
            for cand in range(mv, Mv + 1):
                if cand not in used_set:
                    v = cand
                    break
        return int(v)

    sum_main = sum(main_numbers)
    start6 = (sum_main) % (max_val[5] - min_val[5] + 1) + min_val[5]
    sixth = find_unique(start6, set(main_numbers), 5)
    used = set(main_numbers) | {sixth}
    start7 = (sum_main + sixth) % (max_val[6] - min_val[6] + 1) + min_val[6]
    seventh = find_unique(start7, used, 6)
    return main_numbers + [sixth, seventh]


def main() -> None:
    ap = argparse.ArgumentParser(description="QCBM_qc25_7_v2")
    ap.add_argument("--csv", type=Path, default=_DEFAULT_CSV)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--n-tail",
        type=int,
        default=None,
        metavar="N",
        help="Poslednjih N redova za skaliranje (podrazumevano ceo fajl)",
    )
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument(
        "--save-circuit",
        action="store_true",
        help="Sačuvaj MPL crtež kola u --out-dir",
    )
    ap.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT)
    args = ap.parse_args()

    if not args.csv.is_file():
        print(f"Greška: nema CSV: {args.csv}", file=sys.stderr)
        sys.exit(1)

    np.random.seed(args.seed)
    random.seed(args.seed)
    algorithm_globals.random_seed = args.seed

    data = load_seven_numbers(args.csv)
    n_rows = data.shape[0]
    n_tail = args.n_tail if args.n_tail is not None else n_rows
    n_tail = max(1, min(n_tail, n_rows))

    _ = map_to_indexed_range(data, min_val, max_val)  # validacija opsega kao u polaznom

    print()
    print(f"Učitano kombinacija: {n_rows}, pozicija: 7 (5 u kolu + 2 izvedene)")
    print(f"Za skaliranje: poslednjih {n_tail} redova, prvih {num_positions} brojeva po redu")
    print()

    tail = data[-n_tail:, :num_positions]
    scaler_X = MinMaxScaler()
    X_scaled = scaler_X.fit_transform(tail.astype(np.float64))

    params_list: list[np.ndarray] = []
    for pos in range(num_positions):
        mean_val = int(np.round(X_scaled[:, pos].mean() * (2**num_qubits - 1)))
        layer_params = np.full(
            num_layers * num_qubits,
            mean_val / (2**num_qubits) * 2 * np.pi,
        )
        params_list.append(layer_params)

    y_full = data
    target_counts: dict[str, float] = {}
    for row in y_full:
        bitstr = numbers_to_bitstring(row, num_qubits)
        target_counts[bitstr] = target_counts.get(bitstr, 0) + 1
    for k in list(target_counts.keys()):
        target_counts[k] /= len(y_full)

    sampler = Sampler()
    ansatz = TwoLocal(
        num_qubits=num_qubits,
        rotation_blocks="ry",
        entanglement_blocks="cz",
        entanglement="full",
        reps=2,
    )
    params = np.random.uniform(0, 2 * np.pi, ansatz.num_parameters)
    
    pbar = tqdm(total=len(X_scaled), desc="QCBM trening (no-op kao u polaznom)")
    theta = params.copy()
    for _ in range(len(X_scaled)):
        _ = theta  # mesto za optimizer.minimize(cost, theta) kad verzije budu usklađene
        pbar.update(1)
    pbar.close()

    test_values = [int(val) for val in tail.mean(axis=0)]
    full_circuit = full_qcbm(
        params_list, test_values, num_qubits, num_layers, num_positions
    )

    if args.save_circuit:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib.pyplot as plt

        fig_mpl = full_circuit.draw("mpl", fold=40)
        path = args.out_dir / "full_qcbm.png"
        fig_mpl.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig_mpl)
        print(f"[plot] Sačuvano: {path}")

    job = sampler.run([full_circuit], shots=args.shots)
    result = job.result()
    counts = result.quasi_dists[0]
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    most_prob_bitstring = max(counts, key=counts.get)
    predicted_combo = bitstring_to_loto_with_7(
        most_prob_bitstring,
        n_qubits=num_qubits,
        num_pos=num_positions,
    )

    print()
    print("=== Predviđena sledeća kombinacija (7) ===")
    print(
        "Kombinacija:",
        predicted_combo,
        f"(p={counts[most_prob_bitstring]:.4f})",
    )
    print()
    print("Broj različitih ishoda u distribuciji:", len(counts))
    print("Top 5 najverovatnijih:")
    for bitstr, prob in sorted_counts[:5]:
        combo = bitstring_to_loto_with_7(bitstr, num_qubits, num_positions)
        print(f"  {combo}, p={prob:.4f}")
    print()


if __name__ == "__main__":
    main()


"""
python3 QCBM_qc25_7_v2.py
python3 QCBM_qc25_7_v2.py --save-circuit
python3 QCBM_qc25_7_v2.py --n-tail 1000 --shots 500000
python3 QCBM_qc25_7_v2.py --save-circuit --n-tail 1000 --shots 500000
"""


"""
Učitano kombinacija: 4584, pozicija: 7 (5 u kolu + 2 izvedene)
Za skaliranje: poslednjih 4584 redova, prvih 5 brojeva po redu

/QCBM_qc25_7_v2.py:305: DeprecationWarning: Sampler has been deprecated as of Aer 0.15, please use SamplerV2 instead.
  main()
/QCBM_qc25_7_v2.py:243: DeprecationWarning: The class ``qiskit.circuit.library.n_local.two_local.TwoLocal`` is deprecated as of Qiskit 2.1. 
It will be removed in Qiskit 3.0. Use the function qiskit.circuit.library.n_local instead.
  ansatz = TwoLocal(
QCBM trening: 100%|█| 4584/4584 [00:00<

=== Predviđena sledeća kombinacija (7) ===
Kombinacija: [12, 4, 16, 20, 13, 38, 11] (p=0.0463)

Broj različitih ishoda u distribuciji: 25604
Top 5 najverovatnijih:
  [12, 4, 16, 20, 13, 38, 11], p=0.0463
  [12, 4, 8, 20, 13, 30, 28], p=0.0292
  [4, 4, 16, 20, 13, 30, 28], p=0.0225
  [12, 4, 16, 20, 14, 6, 13], p=0.0179
  [12, 4, 16, 20, 28, 21, 9], p=0.0154



Kombinacija: [12, 4, 8, 20, 13, 30, 28] (p=0.2046)
Kombinacija: [12, 4, 8, 20, 13, 30, 28] (p=0.2047)

"""




"""
Šta v2 radi:

Prvih 5 kolona = ono što ide u QCBM (num_positions=5); poslednja dva broja i dalje iz y_full i bitstring_to_loto_with_7.
map_to_indexed_range nad celom matricom (7 kolona) radi proveru opsega.
argparse: --csv, --seed, --n-tail, --shots, --save-circuit, --out-dir.
Nema IPython zavisnosti.
Seed na numpy, random, algorithm_globals.
Petlja „treninga“ i dalje no-op (optimizacija nije uključena).

Petlja sa bitstring_to_loto_with_7(bitstr, num_qubits, num_positions) već odgovara pozicijskim argumentima.

DeprecationWarning za Sampler i TwoLocal su samo upozorenja za buduće verzije.
"""
