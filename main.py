import numpy as np
from typing import List, Tuple, Optional

class CRT_SparseFFT:

    def __init__(self, N: int, primes: Optional[List[int]] = None):
        self.N = N
        if primes is None:
            self.primes = self._distinct_prime_factors(N)
        else:
            for p in primes:
                if N % p != 0:
                    raise ValueError(f"Prime {p} does not divide N={N}")
            self.primes = primes
        self.product = np.prod(self.primes)
        self.strides = {p: N // p for p in self.primes}
    
    @staticmethod
    def _distinct_prime_factors(n: int) -> List[int]:
        factors = []
        i = 2
        while i * i <= n:
            if n % i == 0:
                factors.append(i)
                while n % i == 0:
                    n //= i
            i += 1 if i == 2 else 2   # after 2, check only odd numbers
        if n > 1:
            factors.append(n)
        return factors
    
    def _subsample_fft(self, x: np.ndarray, p: int) -> np.ndarray:

        step = self.strides[p]
        y = x[::step]                 
        return np.fft.fft(y)
    
    def _detect_active_bins(self, fft_vals: np.ndarray, threshold_factor: float = 1e-6) -> np.ndarray:

        mags = np.abs(fft_vals)
        if np.max(mags) == 0:
            return np.array([], dtype=int)
        thresh = threshold_factor * np.max(mags)
        return np.where(mags > thresh)[0]
    
    @staticmethod
    def _crt_reconstruct(residues: List[int], moduli: List[int], N: int) -> int:

        x = 0
        M = 1
        for r, m in zip(residues, moduli):

            inv = pow(M, -1, m)
            t = ((r - x) % m) * inv % m
            x = x + M * t
            M = M * m
        return x % N
    
    def _generate_candidates(self, active_sets: List[np.ndarray]) -> List[int]:

        if not active_sets:
            return []
       
        max_keep = max(2 * int(np.sqrt(self.N)), 10)
        pruned_sets = [set(active[:max_keep]) for active in active_sets]
        
        candidates = set()
        n_mod = len(self.primes)
        
        def dfs(idx: int, residues: List[int]):
            if idx == n_mod:
                freq = self._crt_reconstruct(residues, self.primes, self.N)
                candidates.add(freq)
                return
            for r in pruned_sets[idx]:
                residues.append(r)
                dfs(idx + 1, residues)
                residues.pop()
        
        dfs(0, [])
        return list(candidates)
    
    def _estimate_amplitude(self, x: np.ndarray, freq: int) -> complex:
 
        n = np.arange(self.N)
        exp = np.exp(-2j * np.pi * freq * n / self.N)
        return np.dot(x, exp) / self.N       # normalising DFT
    
    def recover(self, x: np.ndarray, k: Optional[int] = None) -> List[Tuple[int, complex]]:


        sub_ffts = []
        active_sets = []
        for p in self.primes:
            fft_vals = self._subsample_fft(x, p)
            sub_ffts.append(fft_vals)
            active = self._detect_active_bins(fft_vals)
            active_sets.append(active)
        
        # Step 2: generate candidate frequencies via CRT
        candidate_freqs = self._generate_candidates(active_sets)
        
        # Step 3: estimate amplitude for each candidate
        recovered = []
        for freq in candidate_freqs:
            amp = self._estimate_amplitude(x, freq)
            if np.abs(amp) > 1e-10:          # ignore numerical noise
                recovered.append((freq, amp))
        
        # Step 4: if k is given, keep only the k strongest
        if k is not None:
            recovered.sort(key=lambda pair: -np.abs(pair[1]))
            recovered = recovered[:k]
        
        return recovered
    
    def verify(self, x: np.ndarray, recovered: List[Tuple[int, complex]],
               tol: float = 1e-6) -> Tuple[bool, float]:

        # Reconstruct signal from recovered components
        x_recon = np.zeros(self.N, dtype=complex)
        for freq, amp in recovered:
            n = np.arange(self.N)
            x_recon += amp * np.exp(2j * np.pi * freq * n / self.N)
        
        norm_orig = np.linalg.norm(x)
        if norm_orig == 0:
            error = np.linalg.norm(x - x_recon)
        else:
            error = np.linalg.norm(x - x_recon) / norm_orig
        
        # Explicit conversion to Python bool and float for clean type checking
        success = bool(error < tol)
        error_val = float(error)
        return success, error_val
    
    def run_safe(self, x: np.ndarray, k: Optional[int] = None,
                 tol: float = 1e-6) -> List[Tuple[int, complex]]:
        """
        Run the sparse recovery with a safety certificate. If verification fails,
        the algorithm falls back to a full FFT (baseline) and verifies again.
        
        Args:
            x: Input signal.
            k: Expected sparsity (optional).
            tol: Error tolerance for verification.
        
        Returns:
            Recovered list of (frequency, amplitude) that passes verification.
        """
        recovered = self.recover(x, k)
        ok, err = self.verify(x, recovered, tol)
        if ok:
            return recovered
        
        # Fallback to full FFT
        print(f"Safety certificate failed (error={err:.2e}). Falling back to full FFT.")
        full_fft = np.fft.fft(x)
        mags = np.abs(full_fft)
        if k is None:
            # Estimate k as number of bins above a tolerance – convert to Python int
            k_est = int(np.sum(mags > tol * np.max(mags)))
        else:
            k_est = k
        top_indices = np.argsort(mags)[::-1][:k_est]
        recovered = [(int(idx), full_fft[idx] / self.N) for idx in top_indices]
        ok2, err2 = self.verify(x, recovered, tol)
        if not ok2:
            raise RuntimeError(f"Verification failed even with full FFT (error={err2:.2e})")
        return recovered


# ---------- Baseline (naive) implementation for comparison ----------
def naive_sparse_fft(x: np.ndarray, k: int) -> List[Tuple[int, complex]]:
    """
    Baseline method: compute full FFT, extract k largest magnitude bins.
    """
    fft_vals = np.fft.fft(x)
    mags = np.abs(fft_vals)
    top_idx = np.argsort(mags)[::-1][:k]
    return [(int(idx), fft_vals[idx] / len(x)) for idx in top_idx]