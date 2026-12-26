"""Classifiers for cross-system transfer learning.

A *system* is an acquisition setup: an EEG device with its own montage and
sampling rate. The systems in a cross-system benchmark do not necessarily
share the same channels, so a covariance matrix is only meaningful on the
channels its system records. The classifiers here work on a channel union:
every trial is zero-filled on the channels its system does not record, and
each system is described by a mask matrix selecting the channels it records.

:class:`RecentredMDMM` represents each class by the masked Riemannian mean
of its training covariance matrices [Yger2020]_, after recentering the
covariance matrices of each subject by their Riemannian mean, following
Zanini et al. [Zanini2018]_. Recentering removes the subject-specific shift
of the covariance distribution, which is the main obstacle when the training
and test systems record different subjects.

:class:`TranscendedMDM` does it the other way round [Rodrigues2021]_.
Instead of cutting every trial down to the channels its system records, each
covariance matrix is lifted up to the full channel union: the recorded
block stays as it is, and the channels that system never saw get an
identity matrix. Two trials from the same system keep exactly the same
distance from each other after the lift, so nothing is lost within a
system — but that only gives a common mathematical space to compare
systems in. It does not recover the missing channels, and the distances
between systems are only as meaningful as that construction makes them.
The class centroids are then plain Riemannian means.

References
----------
.. [Yger2020] Yger, F., Chevallier, S., Barthelemy, Q., & Sra, S. (2020).
   Geodesically-convex optimization for averaging partially observed
   covariance matrices. *Asian Conference on Machine Learning*, 417-432.
   https://hal.archives-ouvertes.fr/hal-02984423
.. [Zanini2018] Zanini, P., Congedo, M., Jutten, C., Said, S., &
   Berthoumieu, Y. (2018). Transfer Learning: A Riemannian Geometry
   Framework With Applications to Brain-Computer Interfaces.
   *IEEE Transactions on Biomedical Engineering*, 65(5), 1107-1116.
   https://doi.org/10.1109/TBME.2017.2742541
.. [Rodrigues2021] Rodrigues, P. L. C., Congedo, M., & Jutten, C. (2021).
   Dimensionality Transcending: A Method for Merging BCI Datasets With
   Different Dimensionalities. *IEEE Transactions on Biomedical
   Engineering*, 68(2), 673-684.
   https://doi.org/10.1109/TBME.2020.3010854
.. [Rodrigues2019] Rodrigues, P. L. C., Jutten, C., & Congedo, M. (2019).
   Riemannian Procrustes Analysis: Transfer Learning for Brain-Computer
   Interfaces. *IEEE Transactions on Biomedical Engineering*, 66(8),
   2390-2401. https://doi.org/10.1109/TBME.2018.2889705
"""

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.base import invsqrtm, powm
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import maskedmean_riemann, mean_riemann
from sklearn.utils.validation import check_consistent_length, check_is_fitted


def _mask_matrix(mask):
    """Semi-orthogonal mask matrix of a system."""
    return np.eye(len(mask))[:, mask]


def _validate_masks(covs, masks):
    masks = np.asarray(masks)
    if covs.ndim != 3 or covs.shape[1] != covs.shape[2]:
        raise ValueError("Expected square covariance matrices.")
    if (
        masks.dtype != bool
        or masks.shape != covs.shape[:2]
        or not masks.any(axis=1).all()
    ):
        raise ValueError("Each trial needs a nonempty boolean channel mask.")
    return masks


def _check_target_batch(X):
    if len(X) < 2:
        raise ValueError("Transductive alignment needs at least two target trials.")


def recenter_covariances(covs, masks, groups):
    """Recenter covariance matrices by group, on the masked channels.

    For each group (a subject when fitting, one subject/session when
    predicting) the Riemannian mean of the group's matrices is taken on the
    channels it records, and every matrix is whitened by it:
    ``C' = G^(-1/2) C G^(-1/2)``. After that the group's mean is the
    identity on its recorded channels, so subjects that were shifted apart
    end up on the same scale [Zanini2018]_.

    Parameters
    ----------
    covs : ndarray, shape (n_trials, n_channels, n_channels)
        Covariance matrices on the channel union, zero-filled on the
        channels each trial's system does not record.
    masks : sequence of ndarray, shape (n_channels,), dtype bool
        Boolean mask of the recorded channels, one per trial.
    groups : array-like, shape (n_trials,)
        Group label of each trial, e.g. the subject it comes from. Trials
        of one group must share one mask.

    Returns
    -------
    recentered : ndarray, shape (n_trials, n_channels, n_channels)
        Recentered covariance matrices on the channel union.
    """
    covs = np.asarray(covs, dtype=float)
    masks = _validate_masks(covs, masks)
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("Group labels must be one-dimensional.")
    check_consistent_length(covs, groups)
    recentered = np.zeros_like(covs)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if not len(rows) or not np.all(masks[rows] == masks[rows[0]]):
            raise ValueError("Each subject must have one channel mask.")
        channels = np.flatnonzero(masks[rows[0]])
        idx = np.ix_(rows, channels, channels)
        blocks = covs[idx]
        whitener = invsqrtm(mean_riemann(blocks))
        recentered[idx] = whitener @ blocks @ whitener
    return recentered


def _held_out(devices, training_devices):
    """The device missing from the training devices.

    This only works for leave-one-device-out: exactly one device must be
    missing from the training devices, otherwise there is no single
    held-out device to predict on.
    """
    held_out = set(devices) - set(training_devices)
    if len(held_out) != 1:
        raise ValueError(
            "Expected exactly one held-out device, got "
            f"{len(held_out)}: {sorted(held_out, key=str)}. "
            "These classifiers only support leave-one-device-out."
        )
    (device,) = held_out
    return device


def _training_masks(masks, device, X, y, subject):
    if (
        np.ndim(device) != 1
        or np.ndim(y) != 1
        or (subject is not None and np.ndim(subject) != 1)
    ):
        raise ValueError("Device, subject and class labels must be one-dimensional.")
    check_consistent_length(X, y, device, subject)
    if not masks or not set(device).issubset(masks):
        raise ValueError("Provide masks for all training and target devices.")
    target = _held_out(masks, device)
    _validate_masks(X[:1], [masks[target]])
    return target, _validate_masks(X, [masks[d] for d in device])


class RecentredMDMM(MDM):
    """Minimum distance to masked mean, after recentering by subject.

    Each training subject's covariance matrices are recentered by their
    Riemannian mean before estimating the class centroids, and the
    test trials are recentered by their own (unlabelled) mean before classifying
    them. That only uses the covariance matrices, never the labels
    [Zanini2018]_.

    The test batch is recentered as a single subject/session. That matches
    how :class:`~moabb.evaluations.CrossSubjectEvaluation` scores a
    cross-system fold — one held-out subject/session per call — so do not
    mix trials of several subjects in a single ``predict`` call.
    Supply at least two trials per prediction. ``masks`` maps device names
    to boolean masks over the channel union.
    """

    def __init__(self, masks=None):
        super().__init__()
        self.masks = masks

    def fit(self, X, y, *, device=None, subject=None):
        if device is None:
            raise ValueError("RecentredMDMM needs the `device` metadata.")
        if subject is None:
            raise ValueError("RecentredMDMM needs the `subject` metadata.")
        X, y = np.asarray(X), np.asarray(y)
        target, masks = _training_masks(self.masks, device, X, y, subject)
        X = recenter_covariances(X, masks, subject)
        classes = np.unique(y)
        self.covmeans_ = np.stack(
            [
                maskedmean_riemann(
                    X[y == c], [_mask_matrix(mask) for mask in masks[y == c]], tol=1e-6
                )
                for c in classes
            ]
        )
        self.classes_ = classes
        self.target_ = target
        return self

    def _predict_distances(self, X):
        check_is_fitted(self, "target_")
        _check_target_batch(X)
        mask = _mask_matrix(self.masks[self.target_])
        blocks = mask.T @ np.asarray(X) @ mask
        whitener = invsqrtm(mean_riemann(blocks))
        centered = whitener @ blocks @ whitener
        return np.stack(
            [distance_riemann(centered, mask.T @ G @ mask) for G in self.covmeans_],
            axis=1,
        )


def transcend_covariances(covs, masks):
    """Augment covariance matrices to the channel union, isometrically.

    Each trial's covariance matrix only means something on the channels
    its system records. It is lifted to the full channel union the way
    Rodrigues et al. do [Rodrigues2021]_, Eq. (14): the recorded block
    goes in as it is, and the channels that system never saw get an
    identity matrix. The result is block diagonal, so it stays SPD as
    long as the recorded block is. The identity is just white noise — no
    signal is made up for the missing channels — and two trials from the
    same system keep exactly the same distance after the lift. That only
    says the lift is faithful within a system: it gives one mathematical
    space to compare systems in, it does not recover the missing
    channels.

    Parameters
    ----------
    covs : ndarray, shape (n_trials, n_channels, n_channels)
        Covariance matrices on the channel union, zero-filled on the
        channels each trial's system does not record.
    masks : sequence of ndarray, shape (n_channels,), dtype bool
        Boolean mask of the recorded channels, one per trial.

    Returns
    -------
    transcended : ndarray, shape (n_trials, n_channels, n_channels)
        SPD covariance matrices on the full channel union.
    """
    covs = np.asarray(covs, dtype=float)
    masks = _validate_masks(covs, masks)
    return np.where(masks[:, :, None] & masks[:, None, :], covs, np.eye(covs.shape[-1]))


def match_statistics_covariances(covs, groups):
    """Match the statistics of covariance matrices by group.

    This is a label-free bit of Riemannian Procrustes analysis
    [Rodrigues2019]_, not the full procedure. For each group (a subject when
    fitting, one subject/session when predicting) the matrices are
    recentered by their Riemannian mean, so the group's mean becomes the identity,
    then stretched — each matrix to the power ``1 / sigma``, where
    ``sigma`` is how spread out the group is — so every group ends up
    with dispersion one. It only uses the covariance matrices, never the
    labels.

    The rotation step is left out. It lines up the class means of one
    system with another, and that needs labelled trials from the target
    system. A held-out system has none at prediction time, so there is
    nothing to line up against.

    Parameters
    ----------
    covs : ndarray, shape (n_trials, n_channels, n_channels)
        SPD covariance matrices, all on the same channel space.
    groups : array-like, shape (n_trials,)
        Group label of each trial, e.g. the subject it comes from.

    Returns
    -------
    matched : ndarray, shape (n_trials, n_channels, n_channels)
        Recentered and stretched covariance matrices.
    """
    covs = np.asarray(covs, dtype=float)
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("Group labels must be one-dimensional.")
    check_consistent_length(covs, groups)
    n_channels = covs.shape[-1]
    identity = np.eye(n_channels)
    matched = np.zeros_like(covs)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if not len(idx):
            raise ValueError("Missing group label.")
        blocks = covs[idx]
        center = mean_riemann(blocks)
        whitener = invsqrtm(center)
        centered = whitener @ blocks @ whitener
        squared_distances = distance_riemann(
            centered, np.broadcast_to(identity, centered.shape), squared=True
        )
        dispersion = np.sqrt(np.mean(squared_distances))
        if dispersion > np.sqrt(np.finfo(float).eps):
            matched[idx] = powm(centered, 1.0 / dispersion)
        else:
            matched[idx] = centered
    return matched


class TranscendedMDM(MDM):
    """Minimum distance to mean on dimensionality-transcended covariances.

    Each trial is lifted to the full channel union first (see
    :func:`transcend_covariances`): the recorded block stays, the rest is
    an identity matrix. Trials from systems with different montages then
    live in one SPD space, so a plain minimum distance to mean works,
    with plain Riemannian class centroids. Nothing is thrown away, but
    the lift only makes the systems comparable as maths: it does not
    recover the missing channels, and the results have to show whether
    the distances between systems mean anything.

    With ``subject`` metadata at fit time, the statistics are also matched
    per subject (recenter, then stretch the dispersion to
    one) and the same is done to the test trials using their own unlabelled
    mean and dispersion. Without it, only the lift is applied.

    One catch: the test batch is matched as a single subject/session,
    which is how :class:`~moabb.evaluations.CrossSubjectEvaluation`
    scores a cross-system fold — one held-out subject/session per call —
    so don't mix trials from several subjects in one ``predict`` call.
    Supply at least two trials when matching statistics. ``masks`` maps
    device names to boolean masks over the channel union.
    """

    def __init__(self, masks=None, metric="riemann", n_jobs=1):
        super().__init__(metric=metric, n_jobs=n_jobs)
        self.masks = masks

    def fit(self, X, y, *, device=None, subject=None):
        if device is None:
            raise ValueError("TranscendedMDM needs the `device` metadata.")
        X, y = np.asarray(X), np.asarray(y)
        self.target_, masks = _training_masks(self.masks, device, X, y, subject)
        X = transcend_covariances(X, masks)
        self._match_statistics_ = subject is not None
        if self._match_statistics_:
            X = match_statistics_covariances(X, subject)
        return super().fit(X, y)

    def _predict_distances(self, X):
        check_is_fitted(self, "covmeans_")
        X = np.asarray(X)
        masks = [self.masks[self.target_]] * len(X)
        X = transcend_covariances(X, masks)
        if self._match_statistics_:
            _check_target_batch(X)
            X = match_statistics_covariances(X, np.zeros(len(X), dtype=int))
        return super()._predict_distances(X)
