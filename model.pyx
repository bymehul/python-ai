# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: cdivision=True

import cython
import numpy as np
cimport numpy as cnp
from cython.parallel cimport prange, threadid
from libc.math cimport exp

cdef extern from "omp.h":
    int omp_get_max_threads() nogil


cdef inline double _sigmoid(double x) nogil:
    cdef double e
    if x >= 0.0:
        return 1.0 / (1.0 + exp(-x))
    e = exp(x)
    return e / (1.0 + e)


cdef inline double _dot_row(double[:, :] X,
                            double[:] w,
                            Py_ssize_t row,
                            Py_ssize_t d) nogil:
    cdef Py_ssize_t j
    cdef double acc = 0.0
    for j in range(d):
        acc += X[row, j] * w[j]
    return acc


def vectorize_texts(texts, int dim=8192, bint normalize=True):
    cdef Py_ssize_t n = len(texts)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] X_np = np.zeros((n, dim), dtype=np.float64)
    cdef double[:, :] X = X_np

    cdef Py_ssize_t i, j, m
    cdef object text_obj
    cdef str text
    cdef bytes encoded
    cdef const unsigned char[:] data
    cdef unsigned char c1, c2
    cdef unsigned long long h
    cdef Py_ssize_t idx
    cdef double inv_m

    if dim < 8:
        raise ValueError("dim must be >= 8")

    for i in range(n):
        text_obj = texts[i]
        if isinstance(text_obj, str):
            text = (<str>text_obj).lower()
        else:
            text = str(text_obj).lower()

        encoded = text.encode("ascii", "ignore")
        data = encoded
        m = data.shape[0]
        if m == 0:
            continue

        for j in range(m):
            c1 = data[j]
            h = (<unsigned long long>c1 * 1315423911ULL) + (<unsigned long long>j * 2654435761ULL)
            h ^= (h >> 13)
            idx = <Py_ssize_t>(h % dim)
            X[i, idx] += 1.0

            if j + 1 < m:
                c2 = data[j + 1]
                h = ((<unsigned long long>c1 << 8) | c2) * 2246822519ULL + (<unsigned long long>j * 3266489917ULL)
                h ^= (h >> 15)
                idx = <Py_ssize_t>(h % dim)
                X[i, idx] += 1.0

        if normalize:
            inv_m = 1.0 / m
            for j in range(dim):
                X[i, j] *= inv_m

    return X_np


@cython.boundscheck(False)
@cython.wraparound(False)
def train_cpu(cnp.ndarray[cnp.float64_t, ndim=2] X_np,
              cnp.ndarray[cnp.int32_t, ndim=1] y_np,
              int epochs=25,
              double lr=0.8,
              double l2=1e-6):
    cdef double[:, :] X = X_np
    cdef int[:] y = y_np
    cdef Py_ssize_t n = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t i, j, epoch
    cdef double z, p, err, inv_n
    cdef double bias = 0.0
    cdef double grad_b
    cdef double decay

    if n == 0:
        raise ValueError("X must have at least one sample")
    if y.shape[0] != n:
        raise ValueError("y length must match X rows")

    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_np = np.zeros(d, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] grad_np = np.zeros(d, dtype=np.float64)
    cdef double[:] w = w_np
    cdef double[:] grad = grad_np

    inv_n = 1.0 / n

    for epoch in range(epochs):
        for j in range(d):
            grad[j] = 0.0
        grad_b = 0.0

        for i in range(n):
            z = bias + _dot_row(X, w, i, d)
            p = _sigmoid(z)
            err = p - y[i]

            for j in range(d):
                grad[j] += err * X[i, j]
            grad_b += err

        decay = 1.0 - lr * l2
        for j in range(d):
            w[j] = w[j] * decay - lr * grad[j] * inv_n
        bias -= lr * grad_b * inv_n

    return w_np, bias


@cython.boundscheck(False)
@cython.wraparound(False)
def train_parallel(cnp.ndarray[cnp.float64_t, ndim=2] X_np,
                   cnp.ndarray[cnp.int32_t, ndim=1] y_np,
                   int epochs=25,
                   double lr=0.8,
                   double l2=1e-6):
    cdef double[:, :] X = X_np
    cdef int[:] y = y_np
    cdef Py_ssize_t n = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t i, j, epoch, t
    cdef int tid
    cdef int max_threads = omp_get_max_threads()
    cdef double inv_n
    cdef double bias = 0.0
    cdef double grad_b
    cdef double err_local
    cdef double decay

    if n == 0:
        raise ValueError("X must have at least one sample")
    if y.shape[0] != n:
        raise ValueError("y length must match X rows")
    if max_threads <= 0:
        max_threads = 1

    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_np = np.zeros(d, dtype=np.float64)
    cdef double[:] w = w_np

    cdef cnp.ndarray[cnp.float64_t, ndim=2] grad_thread_np = np.zeros((max_threads, d), dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] grad_b_thread_np = np.zeros(max_threads, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] grad_total_np = np.zeros(d, dtype=np.float64)

    cdef double[:, :] grad_thread = grad_thread_np
    cdef double[:] grad_b_thread = grad_b_thread_np
    cdef double[:] grad_total = grad_total_np

    inv_n = 1.0 / n

    for epoch in range(epochs):
        for t in range(max_threads):
            grad_b_thread[t] = 0.0
            for j in range(d):
                grad_thread[t, j] = 0.0

        with nogil:
            for i in prange(n, schedule="static"):
                tid = threadid()
                err_local = _sigmoid(bias + _dot_row(X, w, i, d)) - y[i]
                for j in range(d):
                    grad_thread[tid, j] += err_local * X[i, j]
                grad_b_thread[tid] += err_local

        for j in range(d):
            grad_total[j] = 0.0
        grad_b = 0.0

        for t in range(max_threads):
            grad_b += grad_b_thread[t]
            for j in range(d):
                grad_total[j] += grad_thread[t, j]

        decay = 1.0 - lr * l2
        for j in range(d):
            w[j] = w[j] * decay - lr * grad_total[j] * inv_n
        bias -= lr * grad_b * inv_n

    return w_np, bias


@cython.boundscheck(False)
@cython.wraparound(False)
def predict_proba_matrix(cnp.ndarray[cnp.float64_t, ndim=2] X_np,
                         cnp.ndarray[cnp.float64_t, ndim=1] w_np,
                         double bias):
    cdef double[:, :] X = X_np
    cdef double[:] w = w_np
    cdef Py_ssize_t n = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t i
    cdef double z

    if w.shape[0] != d:
        raise ValueError("w size must match X feature dimension")

    cdef cnp.ndarray[cnp.float64_t, ndim=1] probs_np = np.zeros(n, dtype=np.float64)
    cdef double[:] probs = probs_np

    for i in range(n):
        z = bias + _dot_row(X, w, i, d)
        probs[i] = _sigmoid(z)

    return probs_np


def predict_texts(texts,
                  cnp.ndarray[cnp.float64_t, ndim=1] w_np,
                  double bias,
                  int dim=8192):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] X = vectorize_texts(texts, dim=dim, normalize=True)
    return predict_proba_matrix(X, w_np, bias)
