namespace Amql.Train;

/// <summary>
/// The kernels of the SOAP-Muon optimiser (<see cref="SoapMuon"/>) that the training kernels did not already have:
/// the orthonormal factor of a QR factorisation, the symmetric eigendecomposition, both of small square matrices,
/// and one elementwise step. The same contract on every backend; a factor's column signs are not part of it.
/// </summary>
public partial interface IBackend
{
    /// <summary>
    /// <paramref name="q"/> = Q of A = QR for a square n × n <paramref name="a"/> (Householder reflections: Golub and
    /// Van Loan, Matrix Computations, 4th ed., §5.2.2), so QᵀQ = I and Qᵀa is upper triangular. Each column of Q is
    /// fixed up to its sign. <paramref name="q"/> must not be <paramref name="a"/>.
    /// </summary>
    void QrOrthonormal(Tensor a, Tensor q);

    /// <summary>
    /// The eigendecomposition of a symmetric n × n <paramref name="a"/>, of which only the upper triangle (row ≤
    /// column) is read: a = V diag(λ) Vᵀ with <paramref name="values"/> (1 × n) λ in descending order and column j of
    /// <paramref name="vectors"/> (n × n) the unit eigenvector of λ_j, up to its sign.
    /// </summary>
    void SymmetricEigen(Tensor a, Tensor vectors, Tensor values);

    /// <summary>y = x / (√v + eps), elementwise (y may be x).</summary>
    void DivideBySqrt(Tensor x, Tensor v, float eps, Tensor y);
}
