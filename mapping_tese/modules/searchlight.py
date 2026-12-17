import numpy as np
from nilearn.decoding import SearchLight
from nilearn.image import new_img_like
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

N_CLASSES = 4


def _fit_searchlight(images, y, groups, mask_img, radius_mm, c, n_jobs):
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("Searchlight labels must contain at least two classes.")

    cv = LeaveOneGroupOut()
    if len(np.unique(groups)) < 3:
        raise ValueError("Leave-one-run-out requires at least three runs.")
    for train_idx, _ in cv.split(np.zeros(len(y)), y, groups):
        if not np.array_equal(np.unique(y[train_idx]), classes):
            raise ValueError("Each training fold must contain every target class.")

    estimator = make_pipeline(
        StandardScaler(),
        LinearSVC(C=c, class_weight="balanced", max_iter=20000),
    )
    searchlight = SearchLight(
        mask_img=mask_img,
        process_mask_img=mask_img,
        radius=radius_mm,
        estimator=estimator,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=n_jobs,
    )
    searchlight.fit(images, y, groups=groups)
    return searchlight.scores_img_


def fit_searchlight_family(X, y, groups, masker, radius_mm=4.0, c=3.0, n_jobs=4):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(groups):
        raise ValueError("X, y and groups must have matching trial counts.")
    if not np.array_equal(np.unique(y), np.arange(N_CLASSES)):
        raise ValueError("Expected multiclass labels 0, 1, 2 and 3.")

    images = masker.inverse_transform(X)
    mask_img = masker.mask_img_
    maps = {
        "multiclass": _fit_searchlight(
            images, y, groups, mask_img, radius_mm, c, n_jobs
        )
    }
    for class_id in range(N_CLASSES):
        binary_y = (y == class_id).astype(np.int64)
        maps[f"ova_{class_id}"] = _fit_searchlight(
            images, binary_y, groups, mask_img, radius_mm, c, n_jobs
        )
    return maps


def permutation_test_searchlight_family(
    X, y, groups, masker, observed_maps, n_permutations=500,
    radius_mm=4.0, c=3.0, n_jobs=4, random_state=42,
):
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)
    images = masker.inverse_transform(X)
    mask = masker.mask_img_.get_fdata().astype(bool)
    rng = np.random.default_rng(random_state)
    null_max = np.empty(n_permutations, dtype=np.float32)

    for permutation in range(n_permutations):
        y_perm = y.copy()
        for run in np.unique(groups):
            idx = np.flatnonzero(groups == run)
            y_perm[idx] = rng.permutation(y_perm[idx])

        permuted_maps = [
            _fit_searchlight(
                images, y_perm, groups, masker.mask_img_, radius_mm, c, n_jobs
            )
        ]
        for class_id in range(N_CLASSES):
            binary_y = (y_perm == class_id).astype(np.int64)
            permuted_maps.append(
                _fit_searchlight(
                    images, binary_y, groups, masker.mask_img_,
                    radius_mm, c, n_jobs,
                )
            )

        null_max[permutation] = max(
            np.nanmax(img.get_fdata()[mask]) for img in permuted_maps
        )

    p_maps = {}
    for name, observed_img in observed_maps.items():
        observed = observed_img.get_fdata()
        corrected_p = (
            1 + (null_max[:, None] >= observed[mask][None, :]).sum(axis=0)
        ) / (n_permutations + 1)
        p_data = np.full(observed.shape, np.nan, dtype=np.float32)
        p_data[mask] = corrected_p
        p_maps[name] = new_img_like(observed_img, p_data, copy_header=True)

    threshold = float(np.quantile(null_max, 0.95))
    return null_max, p_maps, threshold