#!/usr/bin/env python3

"""
Q34 QCA — Quantum Cellular Automata (1D lokalna dinamika) — čisto kvantno.

Non-freq osnova:
  Inicijalno stanje svake pozicije dolazi iz strukturalne kombinatorne
  order-statistike 7-od-N_MAX:
      target_i(prev) = prev + (N_MAX - prev) / (N_NUMBERS - i + 2)
      j_target     = round(target_i) - i     ∈ [0, 32]
  CSV se koristi SAMO za prikaz S̄ info (nije driver).

Koncept (čisto kvantno):
  QCA (Quantum Cellular Automata) je kvantna analogija klasičnih CA: 1D niz ćelija
  (qubit-a) sa LOKALNIM, TRANSLACIJSKI INVARIJANTNIM pravilom koje se ponavlja
  u diskretnim vremenima. Za svaku poziciju i ∈ {1..7}, na NQ = 6 qubit-a
  (Num_i ∈ [i, i+32]), pokreće se QCA:

    1) Inicijalizacija: |j_target⟩ = Π_k X_k^{b_k} |0⟩^⊗6,  b_k = (j_target >> k) & 1
    2) T koraka BRICKWALL 1D QCA dinamike:
          Parni parovi: (q_0, q_1), (q_2, q_3), (q_4, q_5)
          Neparni parovi: (q_1, q_2), (q_3, q_4)
       Lokalni 2-qubit gate (nearest-neighbor):
          G(θ) = RXX(θ) · RYY(θ) · RZZ(θ) = exp(-iθ/2 · (XX + YY + ZZ))
       (Heisenberg XYZ interakcija — standardno lokalno pravilo u 1D kvantnim
       lanicima, koje postepeno širi amplitudu kroz mrežu i meša susedne ćelije.)
    3) Born sempling: Statevector → probs → mask valid j (num > prev_pick,
       num ∈ [i, i+32]) → renormalize → sample sa seeded RNG.
    4) Num_i = i + j*

Diskretan 1D "talas" kroz lanac:
  QCA dinamika propagira informaciju iz inicijalnog j_target paterna kroz 6-qubit
  lanac tokom T koraka. Za dovoljan T i θ, distribucija se spread-uje preko
  susednih (Hamming-srodnih) bit-paterna, dajući joint distribuciju koja NIJE
  koncentrisana na jedno stanje.

Odabir (Born sempling):
  numpy.default_rng(SEED) daje determinističku sekvencu sempli iz kvantnih
  distribucija — ovo je klasična simulacija merenja po Born pravilu, ne klasični ML.
"""


from __future__ import annotations

import csv
import math
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector


# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass


# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4602_k32.csv")
N_NUMBERS = 7
N_MAX = 39

NQ = 6                          # ⌈log₂(33)⌉ = 6 qubit-a po poziciji
DIM = 1 << NQ                   # 64
POS_RANGE = 33                  # Num_i ∈ [i, i+32]

THETA = math.pi / 4             # QCA lokalno pravilo strength (Heisenberg XYZ angle)
T_STEPS = 4                     # broj QCA koraka (brickwall ponavljanja)


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def sort_rows_asc(H: np.ndarray) -> np.ndarray:
    return np.sort(H, axis=1)


# =========================
# Strukturni target (kombinatorna order-statistika, BEZ CSV-a)
# =========================
def target_num_structural(position_1based: int, prev_pick: int) -> float:
    denom = float(N_NUMBERS - position_1based + 2)
    return float(prev_pick) + float(N_MAX - prev_pick) / denom


def compute_j_target(position_1based: int, prev_pick: int) -> Tuple[int, float]:
    target = target_num_structural(position_1based, prev_pick)
    j = int(round(target)) - position_1based
    j = max(0, min(POS_RANGE - 1, j))
    return j, target


# =========================
# QCA: lokalni 2-qubit gate (Heisenberg XYZ)  +  brickwall krug
# =========================
def apply_xyz_local(qc: QuantumCircuit, qa: int, qb: int, theta: float) -> None:
    # G(θ) = RXX(θ) · RYY(θ) · RZZ(θ) ≈ exp(−iθ/2 · (XX + YY + ZZ))
    qc.rxx(theta, qa, qb)
    qc.ryy(theta, qa, qb)
    qc.rzz(theta, qa, qb)


def build_qca_circuit(j_init: int, t_steps: int, theta: float) -> QuantumCircuit:
    qr = QuantumRegister(NQ, name="q")
    qc = QuantumCircuit(qr, name="QCA_6qubit")

    # 1) Inicijalno stanje |j_init⟩ = Π X_k^{b_k} |0⟩^⊗6
    for k in range(NQ):
        if (j_init >> k) & 1:
            qc.x(qr[k])

    # 2) QCA brickwall pattern T_STEPS puta
    for _ in range(t_steps):
        # Parni parovi: (0,1), (2,3), (4,5)
        for k in (0, 2, 4):
            apply_xyz_local(qc, qr[k], qr[k + 1], theta)
        # Neparni parovi: (1,2), (3,4)
        for k in (1, 3):
            apply_xyz_local(qc, qr[k], qr[k + 1], theta)

    return qc


# =========================
# Born sempling iz uslovne (valid-masked) distribucije
# =========================
def qca_pick_one_position(
    position_1based: int,
    prev_pick: int,
    rng: np.random.Generator,
) -> Tuple[int, int, float, float]:
    j_target, target = compute_j_target(position_1based, prev_pick)
    qc = build_qca_circuit(j_target, T_STEPS, THETA)

    sv = Statevector.from_instruction(qc)
    amps = np.asarray(sv.data, dtype=np.complex128)
    probs = (np.abs(amps) ** 2).real

    # Validity mask
    mask = np.zeros(DIM, dtype=np.float64)
    for j in range(POS_RANGE):
        num = position_1based + j
        if 1 <= num <= N_MAX and num > prev_pick:
            mask[j] = 1.0

    probs_valid = probs * mask
    s = float(probs_valid.sum())
    if s < 1e-15:
        # Fallback
        for j in range(POS_RANGE):
            num = position_1based + j
            if 1 <= num <= N_MAX and num > prev_pick:
                return num, j_target, target, 0.0
        return max(prev_pick + 1, position_1based), j_target, target, 0.0

    probs_valid /= s
    j_sampled = int(rng.choice(DIM, p=probs_valid))
    num = position_1based + j_sampled
    return num, j_target, target, float(probs_valid[j_sampled])


# =========================
# Autoregresivni run preko 7 pozicija (reciklirani 6-qubit registar)
# =========================
def run_qca_autoregressive() -> List[int]:
    rng = np.random.default_rng(SEED)
    picks: List[int] = []
    prev_pick = 0

    for i in range(1, N_NUMBERS + 1):
        num, j_target, target, p = qca_pick_one_position(i, prev_pick, rng)
        picks.append(int(num))
        print(
            f"  [pos {i}] target={target:.3f}  j_target={j_target:2d}  "
            f"num={num:2d}  P(sample)={p:.4f}"
        )
        prev_pick = int(num)

    return picks


# =========================
# Main
# =========================
def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Nema CSV: {CSV_PATH}")

    H = load_rows(CSV_PATH)
    H_sorted = sort_rows_asc(H)
    S_bar = float(H_sorted.sum(axis=1).mean())

    print("=" * 74)
    print("Q34 QCA — 1D Quantum Cellular Automata (čisto kvantno)")
    print("=" * 74)
    print(f"CSV:            {CSV_PATH}")
    print(f"Broj redova:    {H.shape[0]}")
    print(f"Qubit budget:   {NQ} po poziciji (dim={DIM})")
    print(f"Pozicija opseg Num_i ∈ [i, i+{POS_RANGE - 1}]    (i=1..7)")
    print(f"Lokalni gate:   G(θ) = RXX·RYY·RZZ  (Heisenberg XYZ)")
    print(f"θ:              {THETA:.4f} rad  (= π/4)")
    print(f"T koraka:       {T_STEPS}  (brickwall ponavljanja)")
    print(f"Srednja suma S̄: {S_bar:.3f}   (CSV info, nije driver)")
    print(f"Seed:           {SEED}   (Born sampling)")
    print()
    print("QCA dinamika (po poziciji, 6 qubit-a):")
    print("  Init:  |j_target⟩ = Π X_k^{b_k} |0⟩^⊗6")
    print("  Step:  brickwall — parni parovi (0,1),(2,3),(4,5) pa (1,2),(3,4)")
    print("  Meas:  Statevector → mask valid → Born sample")
    print()

    picks = run_qca_autoregressive()

    n_odd = sum(1 for v in picks if v % 2 == 1)
    gaps = [picks[i + 1] - picks[i] for i in range(N_NUMBERS - 1)]

    print()
    print("=" * 74)
    print("REZULTAT Q34 (NEXT kombinacija)")
    print("=" * 74)
    print(f"Suma:  {sum(picks)}   (S̄={S_bar:.2f})")
    print(f"#odd:  {n_odd}")
    print(f"Gaps:  {gaps}")
    print(f"Predikcija NEXT: {picks}")


if __name__ == "__main__":
    main()



"""
==========================================================================
Q34 QCA — 1D Quantum Cellular Automata (čisto kvantno)
==========================================================================
CSV:            /data/loto7hh_4602_k32.csv
Broj redova:    4602
Qubit budget:   6 po poziciji (dim=64)
Pozicija opseg Num_i ∈ [i, i+32]    (i=1..7)
Lokalni gate:   G(θ) = RXX·RYY·RZZ  (Heisenberg XYZ)
θ:              0.7854 rad  (= π/4)
T koraka:       4  (brickwall ponavljanja)
Srednja suma S̄: 140.509   (CSV info, nije driver)
Seed:           39   (Born sampling)

QCA dinamika (po poziciji, 6 qubit-a):
  Init:  |j_target⟩ = Π X_k^{b_k} |0⟩^⊗6
  Step:  brickwall — parni parovi (0,1),(2,3),(4,5) pa (1,2),(3,4)
  Meas:  Statevector → mask valid → Born sample

  [pos 1] target=4.875  j_target= 4  num= 9  P(sample)=0.2852
  [pos 2] target=13.286  j_target=11  num=16  P(sample)=0.2016
  [pos 3] target=19.833  j_target=17  num=20  P(sample)=0.1420
  [pos 4] target=23.800  j_target=20  num=22  P(sample)=0.2873
  [pos 5] target=26.250  j_target=21  num=30  P(sample)=0.1037
  [pos 6] target=33.000  j_target=27  num=36  P(sample)=0.2441
  [pos 7] target=37.500  j_target=31  num=38  P(sample)=1.0000

==========================================================================
REZULTAT Q34 (NEXT kombinacija)
==========================================================================
Suma:  171   (S̄=140.51)
#odd:  1
Gaps:  [7, 4, 2, 8, 6, 2]
Predikcija NEXT: [9, 16, 20, 22, 30, 36, 38]
"""



"""
REZULTAT — Q34 QCA (Quantum Cellular Automata, 1D)
-----------------------------------------------------------------------
(Popunjava se iz printa main()-a nakon pokretanja.)

Koncept:
  • Čisto kvantno: Heisenberg XYZ lokalni unitari + Born sempling.
  • 1D QCA paradigma: 6-qubit lanac, brickwall pattern, translacijska
    invarijantnost po prostoru, diskretna evolucija po vremenu (T koraka).
  • Non-freq: inicijalni state dolazi iz kombinatorne order-statistike.
  • NQ = 6 qubit-a po poziciji; reciklirani registar.
  • Born sempling kroz seeded numpy RNG (default_rng(39)).

Tehnike:
  • Lokalni gate G(θ) = RXX(θ) · RYY(θ) · RZZ(θ)  (Heisenberg XYZ)
  • Brickwall: even (0,1),(2,3),(4,5) pa odd (1,2),(3,4), T_STEPS puta
  • Born sampling iz conditional (valid-masked) distribucije

Prednosti:
  • 1D QCA je prirodni lokalni model na 6-qubit mreži — direktno reflektuje
    Hamming-adjacency 6-bit indeksa.
  • Heisenberg XYZ širi amplitudu sa inicijalnog j_target paterna na bliske
    bit-patterne — daje strukturnu varijansu oko order-stat target-a.
  • Nema globalnog optimizatora niti adiabatskog rasporeda — čista iterirana
    lokalna dinamika.

Nedostaci / ograničenja:
  • Fiksan θ i T (nema grid-a).
  • Seed-driven sempling: jedan "draw" po pokretanju.
  • Target ostaje order-stat aproksimacija; QCA pomera oko njega ali
    ne menja osnovnu strukturu predikcije.
"""
