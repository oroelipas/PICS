from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
import numpy as np

from tfm_cc.utils.paths import change_permissions_rw
from tfm_cc.utils.preprocessing import select_X_y_with_indexes
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import OneHotEncoder, StandardScaler

METHODS_RENAME = {
    "RandomUnderSamplerUnsupervised": "Random Unsupervised",
    "KMedoidsUnderSamplerK-medoids++AlternateEuclidean": "K-Medoids-Alt-Euc",
    "KMedoidsUnderSamplerK-medoids++AlternateCosine": "K-Medoids-Alt-Cos",
    "KMedoidsUnderSamplerBuildFasterpamEuclidean": "K-Medoids-FPam-Euc",
    "KMedoidsUnderSamplerBuildFasterpamCosine": "K-Medoids-FPam-Cos",
    "KCenterGreedySamplerEuclidean": "KCenterGreedy-Euc",
    "KCenterGreedySamplerCosine": "KCenterGreedy-Cos",
    "MaxHerdingUnderSamplerRbf": "MaxHerding",
    "LeverageScoreUnderSamplerPCA20": "LeverageScore"
}


def _shorten_method_title(title):
    if title is None:
        return None
    return "\n".join(METHODS_RENAME.get(line, line) for line in str(title).splitlines())


def _get_umap_class():
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError(
            "projection_method='UMAP' requires the optional dependency 'umap-learn'. "
            "Install it with `uv add umap-learn`."
        ) from exc
    return UMAP

##################################################################################################
#                                                                                                #
#  Visualization functions extracted and adapted from Zeus for use across all encoders           #
#                                                                                                #
##################################################################################################


def normalize_projection_method(projection_method: str) -> str:
    projection_method = str(projection_method).upper()
    if projection_method in {"PLSDA", "PLS_DA"}:
        projection_method = "PLS-DA"
    if projection_method not in {"PCA", "LDA", "PLS-DA", "UMAP"}:
        raise ValueError(
            f"projection_method must be 'PCA', 'LDA', 'PLS-DA' or 'UMAP', got {projection_method!r}"
        )
    return projection_method


def _decision_boundary_output_path(output_path, projection_method: str):
    if output_path is None:
        return None
    output_path = Path(output_path)
    if output_path.parent.name == projection_method:
        return output_path
    return output_path.parent / projection_method / output_path.name


def _normalize_selected_indices_sets(selected_indices):
    if selected_indices is None:
        return [None]
    if isinstance(selected_indices, np.ndarray):
        if selected_indices.ndim == 1:
            return [selected_indices.astype(int)]
        return [np.asarray(indices, dtype=int) for indices in selected_indices]
    if isinstance(selected_indices, (list, tuple)):
        if len(selected_indices) == 0:
            return []
        if all(np.isscalar(index) for index in selected_indices):
            return [np.asarray(selected_indices, dtype=int)]
        return [np.asarray(indices, dtype=int) for indices in selected_indices]
    return [np.asarray(selected_indices, dtype=int)]


def _selected_indices_for_scatter(selected_indices_sets):
    if not selected_indices_sets or all(indices is None for indices in selected_indices_sets):
        return None
    non_empty_indices = [
        np.asarray(indices, dtype=int).ravel()
        for indices in selected_indices_sets
        if indices is not None and len(indices) > 0
    ]
    if not non_empty_indices:
        return None
    return np.unique(np.concatenate(non_empty_indices))


def _predict_mean_probabilities(clf, X_train, y_train, grid, selected_indices_sets):
    all_class_labels = np.asarray(np.unique(y_train))
    probability_sum = np.zeros((grid.shape[0], len(all_class_labels)), dtype=float)
    n_predictions = 0

    for indices in selected_indices_sets:
        if indices is None:
            x_sel, y_sel = X_train, y_train
        else:
            if len(indices) == 0:
                continue
            x_sel, y_sel = select_X_y_with_indexes(X_train, y_train, indices)

        clf.fit(x_sel, y_sel)
        probabilities = clf.predict_proba(grid)
        class_labels = (
            clf.get_class_labels(y_sel)
            if hasattr(clf, "get_class_labels")
            else getattr(clf, "classes_", np.unique(y_sel))
        )
        class_labels = np.asarray(class_labels)

        for source_idx, class_label in enumerate(class_labels):
            target_positions = np.where(all_class_labels == class_label)[0]
            if len(target_positions) == 0:
                continue
            probability_sum[:, target_positions[0]] += probabilities[:, source_idx]
        n_predictions += 1

    if n_predictions == 0:
        raise ValueError("selected_indices must contain at least one non-empty selection.")

    return probability_sum / n_predictions, all_class_labels


def _test_auc_summary(test_aucs):
    if test_aucs is None:
        return None
    aucs = np.asarray(test_aucs, dtype=float)
    valid_aucs = aucs[np.isfinite(aucs)]
    if len(valid_aucs) == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid_aucs)), float(np.std(valid_aucs))


def plot_decision_boundary(
    dataset_name,
    clf,
    X_train,
    y_train,
    output_path=None,
    X_test=None,
    test_aucs=None,
    grid_size: int = 50,
    margin: float = 0.35,
    selected_indices=None,
    ax=None,
    title=None,
    ylabel=None,
    projection_method: str = "PLS-DA",
) -> None:
    
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    if X_test is not None:
        X_test = np.asarray(X_test)
    X_domain = X_train if X_test is None else np.vstack([X_train, np.asarray(X_test)])
    if X_train.ndim != 2 or X_train.shape[1] < 2:
        raise ValueError(f"plot_decision_boundary expects at least 2 features, got shape={X_train.shape}")

    projection_method = normalize_projection_method(projection_method)
    selected_indices_sets = _normalize_selected_indices_sets(selected_indices)
    test_auc_summary = _test_auc_summary(test_aucs)

    # TODO: deberiamos hacer un one-hot-encoding de las categoricas para hacer pca???
    if X_train.shape[1] > 2:

        # METODOS RECOMENDADOS POR  CHATGPT:
        #  1. PLS-DA: (Partial Least Squares Discriminant Analysis
        #  2. NCA
        #  3. LDA + PCA residual
        #  4. ¿UN?supervised UMAP


        if projection_method == "PCA":
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            projection = PCA(n_components=2)
            X_train_plot = projection.fit_transform(X_train_scaled)
            inverse_transform = lambda X: scaler.inverse_transform(projection.inverse_transform(X))
            x_label = "PC1"
            y_label = "PC2"
        elif projection_method == "LDA":
            max_lda_components = min(X_train.shape[1], len(np.unique(y_train)) - 1)
            if max_lda_components < 2:
                raise ValueError(
                    "LDA projection requires at least 3 classes to produce 2 components. "
                    "Use projection_method='PCA' or projection_method='PLS-DA' for this dataset."
                )
            projection = LinearDiscriminantAnalysis(n_components=2)
            X_train_plot = projection.fit_transform(X_train, y_train)
            scalings = projection.scalings_[:, :2]
            offset = projection.xbar_ if projection.solver == "svd" else np.zeros(X_train.shape[1])
            inverse_transform = lambda X: X @ np.linalg.pinv(scalings) + offset
            x_label = "LD1"
            y_label = "LD2"
        elif projection_method == "PLS-DA":
            projection = PLSRegression(n_components=2)
            # One-hot encode multiclass labels so PLS-DA does not induce an artificial class order.
            y_train_one_hot = OneHotEncoder(sparse_output=False).fit_transform(y_train.reshape(-1, 1))
            X_train_plot = projection.fit_transform(X_train, y_train_one_hot)[0]
            inverse_transform = projection.inverse_transform
            x_label = "PLS1"
            y_label = "PLS2"
        elif projection_method == "UMAP":
            UMAP = _get_umap_class()
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            n_neighbors = min(15, max(2, X_train.shape[0] - 1))
            projection = UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                random_state=42,
                transform_seed=42,
            )
            X_train_plot = projection.fit_transform(X_train_scaled, y=y_train)
            inverse_transform = lambda X: scaler.inverse_transform(projection.inverse_transform(X))
            x_label = "UMAP1"
            y_label = "UMAP2"
        else:
            raise ValueError(f"Unsupported projection_method: {projection_method}")

        X_domain_projection_input = scaler.transform(X_domain) if projection_method in {"PCA", "UMAP"} else X_domain
        X_domain_plot = projection.transform(X_domain_projection_input)
        x_min, x_max = X_domain_plot[:, 0].min() - margin, X_domain_plot[:, 0].max() + margin
        y_min, y_max = X_domain_plot[:, 1].min() - margin, X_domain_plot[:, 1].max() + margin
        xx_plot, yy_plot = np.meshgrid(
            np.linspace(x_min, x_max, grid_size),
            np.linspace(y_min, y_max, grid_size),
        )
        grid_plot = np.column_stack([xx_plot.ravel(), yy_plot.ravel()])
        grid = inverse_transform(grid_plot).astype(np.float32)
    else:
        x_min, x_max = X_domain[:, 0].min() - margin, X_domain[:, 0].max() + margin
        y_min, y_max = X_domain[:, 1].min() - margin, X_domain[:, 1].max() + margin
        xx_plot, yy_plot = np.meshgrid(
            np.linspace(x_min, x_max, grid_size),
            np.linspace(y_min, y_max, grid_size),
        )
        grid = np.column_stack([xx_plot.ravel(), yy_plot.ravel()]).astype(np.float32)
        X_train_plot = X_train
        x_label = "x1"
        y_label = "x2"

    class_markers = {0: "o", 1: "^", 2: "s", 3: "P", 4: "X", 5: "D"}
    class_colors = {0: "#1f77b4", 1: "#d62728", 2: "#2ca02c", 3: "#ff7f0e", 4: "#9467bd", 5: "#8c564b"}

    grid_probabilities_raw, class_labels = _predict_mean_probabilities(
        clf,
        X_train,
        y_train,
        grid,
        selected_indices_sets,
    )
    is_multiclass = len(class_labels) > 2

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.0, 5.8))
    else:
        fig = ax.figure

    if is_multiclass:
        grid_class_positions = np.argmax(grid_probabilities_raw, axis=1)
        multiclass_colors = [
            class_colors.get(int(class_label), "white")
            for class_label in class_labels
        ]
        grid_classes_plot = grid_class_positions.reshape(xx_plot.shape)
        ax.contourf(
            xx_plot,
            yy_plot,
            grid_classes_plot,
            levels=np.arange(len(class_labels) + 1) - 0.5,
            cmap=ListedColormap(multiclass_colors),
            alpha=0.42,
        )
        if len(class_labels) > 1:
            ax.contour(
                xx_plot,
                yy_plot,
                grid_classes_plot,
                levels=np.arange(0.5, len(class_labels) - 0.5, 1.0),
                colors="black",
                linewidths=1.2,
            )
    else:
        positive_class = 1 if 1 in class_labels else class_labels[-1]
        positive_class_position = np.where(class_labels == positive_class)[0][0]
        grid_probabilities = grid_probabilities_raw[:, positive_class_position]
        ax.contourf(
            xx_plot,
            yy_plot,
            grid_probabilities.reshape(xx_plot.shape),
            levels=np.linspace(0.0, 1.0, 101),
            cmap="bwr",
            vmin=0.0,
            vmax=1.0,
            alpha=0.72,
        )
        ax.contour(
            xx_plot,
            yy_plot,
            grid_probabilities.reshape(xx_plot.shape),
            levels=[0.5],
            colors="black",
            linewidths=1.2,
        )

    for class_value in np.unique(y_train):
        mask = y_train == class_value
        ax.scatter(
            X_train_plot[mask, 0],
            X_train_plot[mask, 1],
            s=28,
            c=class_colors.get(int(class_value), "white"),
            marker=class_markers.get(int(class_value), "o"),
            edgecolors="black",
            linewidths=0.45,
            label=f"Train clase {class_value}",
        )

    selected_indices_scatter = _selected_indices_for_scatter(selected_indices_sets)
    if selected_indices_scatter is not None:
        for class_value in np.unique(y_train[selected_indices_scatter]):
            selected_mask = y_train[selected_indices_scatter] == class_value
            class_selected_indices = selected_indices_scatter[selected_mask]
            ax.scatter(
                X_train_plot[class_selected_indices, 0],
                X_train_plot[class_selected_indices, 1],
                s=118,
                c=class_colors.get(int(class_value), "white"),
                marker=class_markers.get(int(class_value), "o"),
                edgecolors="black",
                linewidths=1.8,
                label=f"Selected clase {class_value}",
                zorder=6,
            )

    title_lines = []
    if title is not None and str(title):
        title_lines.append(_shorten_method_title(title))
    if test_auc_summary is not None:
        auc_mean, auc_std = test_auc_summary
        title_lines.append(f"Test AUC: {auc_mean:.3f}+-{auc_std:.3f}")
    ax.set_title("\n".join(title_lines), fontsize=22)
    ax.set_xlabel("")
    ax.set_ylabel("" if ylabel is None else ylabel, fontsize=22)
    ax.set_aspect("equal", adjustable="box")
    if output_path is not None:
        output_path = _decision_boundary_output_path(output_path, projection_method)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_path, dpi=220)
        plt.close(fig)
        change_permissions_rw(output_path)


def visualize_tsne(X_lat, X, y_true, plots_path, method_name, seed=42):
    X_np = X.numpy()
    y_true_np = y_true.numpy()

    tsne = TSNE(n_components=2, learning_rate='auto', init='random', perplexity=7, random_state=seed)
    #print("X_np: ", X_np.shape)
    #tsne = PCA(n_components=2)
    out_dim = tsne.fit_transform(X_np)

    tsne = TSNE(n_components=2, learning_rate='auto', init='random', perplexity=7, random_state=seed)
    #print("output: ", output.shape)
    #tsne = PCA(n_components=2)
    out_dim2 = tsne.fit_transform(X_lat)

    cmap = plt.cm.get_cmap('tab10', 10)
    colors_y_true = cmap(y_true_np)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].scatter(out_dim[:, 0], out_dim[:, 1], c=colors_y_true, s=10, alpha=0.7)
    #axes[0].set_title("Input space")
    axes[0].axis('off')

    axes[1].scatter(out_dim2[:, 0], out_dim2[:, 1], c=colors_y_true, s=10, alpha=0.7)
    #axes[1].set_title("ZEUS representation")
    axes[1].axis('off')

    # Get the positions in figure coordinates
    posA = axes[0].get_position()
    posB = axes[1].get_position()

    start = (5*posA.x1/6 + 0.02, 5 * (posA.y0 + posA.y1) / 6 - 0.03)
    end = (posB.x0 + 1*posA.x1/6 - 0.02, 5 * (posB.y0 + posB.y1) / 6 - 0.03)

    # Add arrow
    arrow = FancyArrowPatch(start, end,
                            transform=fig.transFigure,
                            connectionstyle="arc3,rad=-0.3",
                            arrowstyle='->',
                            mutation_scale=25,
                            color='black',
                            linewidth=4)

    fig.patches.append(arrow)

    # Add label above the arrow
    mid_x = (start[0] + end[0]) / 2
    mid_y = 5 * (posB.y0 + posB.y1) / 6 + 0.05
    fig.text(mid_x, mid_y, method_name, ha='center', va='bottom', fontsize=24)

    plt.tight_layout()

    plt.tight_layout()
    plt.savefig(plots_path, dpi=300)
    plt.close()


def visualize_pca(X_lat, X, y_true, plots_path, method_name):
    """    
    Draws two scatter plots with PCA of the original and latent spaces.
    Adds an arrow between them with the method name above it.
    - X_lat: np.array
    - X: pd.DataFrame
    - y_true: pd.Series
    """
  
    X_np = X.values if hasattr(X, 'values') else X.numpy()
    y_true_np = y_true.numpy() if hasattr(y_true, 'numpy') else y_true

    pca = PCA(n_components=2)
    out_dim = pca.fit_transform(X_np)

    pca = PCA(n_components=2)
    out_dim2 = pca.fit_transform(X_lat)

    cmap = plt.cm.get_cmap('tab10', 10)
    colors_y_true = cmap(y_true_np)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].scatter(out_dim[:, 0], out_dim[:, 1], c=colors_y_true, s=10, alpha=0.7)
    #axes[0].set_title("Input space")
    axes[0].axis('off')

    axes[1].scatter(out_dim2[:, 0], out_dim2[:, 1], c=colors_y_true, s=10, alpha=0.7)
    #axes[1].set_title("ZEUS representation")
    axes[1].axis('off')

    # Get the positions in figure coordinates
    posA = axes[0].get_position()
    posB = axes[1].get_position()

    start = (5*posA.x1/6 + 0.02, 5 * (posA.y0 + posA.y1) / 6 - 0.03)
    end = (posB.x0 + 1*posA.x1/6 - 0.02, 5 * (posB.y0 + posB.y1) / 6 - 0.03)

    # Add arrow
    arrow = FancyArrowPatch(start, end,
                            transform=fig.transFigure,
                            connectionstyle="arc3,rad=-0.3",
                            arrowstyle='->',
                            mutation_scale=25,
                            color='black',
                            linewidth=4)

    fig.patches.append(arrow)

    # Add label above the arrow
    mid_x = (start[0] + end[0]) / 2
    mid_y = 5 * (posB.y0 + posB.y1) / 6 + 0.05
    fig.text(mid_x, mid_y, method_name, ha='center', va='bottom', fontsize=24)

    plt.tight_layout()

    plt.tight_layout()
    plt.savefig(plots_path, dpi=300)
    plt.close()



def show_scatter_plots(results, encoder: str, original_baseline: str, latent_method: str, filename: str = None, percentages: list = [100, 10, 5]):

    """
    Creates one scatter plot for each data reduction percentage.
    Compares the performance of a method in the original space against another in the latent space.
    Usually: Original-XGBoost vs Latent-LR
    """
    percentages = [f"{p}%" for p in percentages]

    fig, axs = plt.subplots(1, len(percentages), figsize=(7*len(percentages), 6))
    for i, percent in enumerate(percentages):
        x_values = results[(f"Original Space ({percent})", original_baseline)].values
        y_values = results[(f"Latent Space ({percent})", latent_method)].values

        axs[i].scatter(x_values, y_values, color='blue', alpha=0.6)
        axs[i].plot([0.5, 1], [0.5, 1], 'black')  # Diagonal line for reference
        axs[i].set_title(percent)
        axs[i].set_xlabel(f'{original_baseline} in Original Space')
        axs[i].set_ylabel(f'{latent_method} with {encoder} Latent Space')

    plt.suptitle(f'Performance Comparison: Original Space vs {encoder} Latent Space', fontsize=16)
    
    if filename:
        plt.savefig(filename, dpi=300)
        plt.close()
    else:
        plt.show()
