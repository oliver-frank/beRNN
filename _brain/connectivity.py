import numpy as np
import pandas as pd
import os

import scipy.stats
from bids.layout import BIDSLayout
from scipy.io import loadmat
from nilearn.plotting import plot_matrix
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib.colors import LinearSegmentedColormap

pio.renderers.default = "browser"

###############################################################################
## Global Settings
###############################################################################

# choose atlas
atlas = "4S256Parcels"

# set paths to directories
path_qsirecon = '/zi/flstorage/group_csp/in_house_datasets/bernn/mri/derivatives/qsirecon_1.1.1/derivatives/qsirecon-MRtrix3_act-FAST/'
path_xcpd = '/zi/flstorage/group_csp/in_house_datasets/bernn/mri/derivatives/xcpd_0.11.1/'
# path_qsirecon = 'W:/group_csp/in_house_datasets/bernn/mri/derivatives/qsirecon_1.1.1/derivatives/qsirecon-MRtrix3_act-FAST/'
# path_xcpd = 'W:/group_csp/in_house_datasets/bernn/mri/derivatives/xcpd_0.11.1/'

# get atlas labels (is identical for xcpd and qsirecon)
atlas_info = pd.read_csv(f"{path_xcpd}atlases/atlas-{atlas}/atlas-{atlas}_dseg.tsv", sep='\t')
atlas_info.loc[atlas_info['atlas_name'] == 'CIT168Subcortical', 'network_label'] = 'SC'
atlas_info.loc[atlas_info['atlas_name'] == 'ThalamusHCP', 'network_label'] = 'SC'
atlas_info.loc[atlas_info['atlas_name'] == 'SubcorticalHCP', 'network_label'] = 'SC'
atlas_info.loc[atlas_info['atlas_name'] == 'Cerebellum', 'network_label'] = 'Cerebellum'
atlas_info.loc[:, 'hemisphere'] = atlas_info['label'].str.extract('(LH|RH)')
atlas_labels = pd.MultiIndex.from_frame(atlas_info.loc[:, ['index', 'label', 'network_label', 'hemisphere']])

# choose sessions
sessions = ['01', '02', '03', '04', '05']

# set path to output
path_output = '/zi/flstorage/group_csp/analyses/oliver.frank/share/'
# path_output = 'W:/group_csp/analyses/oliver.frank/share/'

###############################################################################
## DWI Settings - not used for paper nor thesis
###############################################################################

# # choose measure for adjacency matrices (see:
# # https://qsirecon.readthedocs.io/en/latest/builtin_workflows.html#mrtrix3-connectivity-measures)
# measure = 'sift_invnodevol_radius2_count_connectivity'
#
# # should diagonal be set to 0 (remove self connections)?
# zero_diagonal = False
#
# # mapping variable for conn_mat values
# mapping = ['relative', 'min-max', 'standardized'][1]
#
# # create colorscale that goes from absolute white to absoute red
# white_to_red = LinearSegmentedColormap.from_list('white_to_red', [(0, 'white'), (1, 'red')])
#
# layout = BIDSLayout(path_qsirecon, is_derivative=True)

# ###############################################################################
# ## DWI
# ###############################################################################
# df = layout.to_df()
#
# # create session column and replace subject id
# df['session'] = df['subject'].str.extract("(\d{2}$)")
# df['subject'] = df['subject'].str.extract("(?<=SNIP)([A-Z0-9]+(?=\d{2}$))")
#
# # filter for sessions of interest
# df = df.loc[df['session'].isin(sessions)]
#
# # filter for .mat files that contain adjacency matrices
# df = df.query("suffix == 'connectivity' & extension == '.mat'")
#
# # post-process the adjacency matrices
# for idx, row in df.iterrows():
#
#     row = row.to_dict()
#     path = row['path']
#     subject = row['subject']
#     session = row['session']
#     results = loadmat(path, squeeze_me=True)
#     conn_mat = results[f"atlas_{atlas}_{measure}"]
#     conn_mat_labels = results[f"atlas_{atlas}_region_labels"]
#
#     # set diagonal to 0
#     if zero_diagonal:
#         conn_mat[np.diag_indices_from(conn_mat)] = 0
#
#     # scale weights by multiplying with mu
#     if measure.startswith('sift'):
#         mu = np.loadtxt(
#             f'{path_qsirecon}sub-SNIP{subject}{session}/dwi/sub-SNIP{subject}{session}_dir-PA_space-ACPC_model-sift2_mu.txt')
#         conn_mat = conn_mat * mu
#
#     # normalize matrix so all values are in the range of 0-1
#     if mapping == 'relative':
#         conn_mat = conn_mat / conn_mat.sum()
#     # perform real min-max normalization
#     elif mapping == 'min-max':
#         min_val = conn_mat.min()
#         max_val = conn_mat.max()
#         conn_mat = (conn_mat - min_val) / (max_val - min_val)
#     # perform z-standardization
#     elif mapping == 'standardized':
#         mean_val = conn_mat.mean()
#         std_val = conn_mat.std()
#         standardized_matrix = (conn_mat - mean_val) / std_val
#
#     # save in output
#     path_conn_mat = os.path.join(path_output, 'adjacency_matrices_dti',
#                                  f'sub-{subject}_ses-{session}_atlas-{atlas}_mapping-{mapping}.npy')
#     np.save(path_conn_mat, conn_mat)
#
#     # plot matrix
#     # plt.figure()
#     # display = plot_matrix(conn_mat,title=f"{subject}-{session}",cmap=white_to_red)


###############################################################################
## fMRI
###############################################################################
# load output from xcpd
layout = BIDSLayout(path_xcpd,is_derivative=True)
df = layout.to_df()

# create session column and replace subject id
df['session'] = df['subject'].str.extract("(\d{2}$)")
df['subject'] = df['subject'].str.extract("(?<=SNIP)([A-Z0-9]+(?=\d{2}$))")

# filter for sessions of interest
df = df.loc[df['session'].isin(sessions)]

# filter for .tsv files that contain functional connectivity
df = df.query("suffix == 'relmat' & extension == '.tsv'")
df = df.loc[df['segmentation'] == atlas]

# load the matrices
df.loc[:, 'conn_mat'] = df['path'].apply(lambda path: pd.read_csv(path, sep='\t', index_col=0).values)

# optional: plot each matrix
for idx, row in df.iterrows():
    row = row.to_dict()
    path = row['path']
    subject = row['subject']
    session = row['session']
    task = row['task']
    conn_mat = row['conn_mat']  # # read in atlas image and corresponding atlas info

    path_conn_mat = os.path.join(path_output, 'functional_matrices',
                                 f'sub-{subject}_ses-{session}-task-{task}-atlas-{atlas}.npy')
    np.save(path_conn_mat, conn_mat)

    # plt.figure()
    # display = plot_matrix(conn_mat,title=f"{subject}-{session}-{task}")

# # compute within subject mean across all sessions for that subject
# subject_means = (
#     df.groupby("subject")["conn_mat"]
#     .apply(lambda conn_mats: np.nanmean(np.stack(conn_mats), axis=0))
#     .reset_index()
# )
#
# # optional: plot means for subjects
# for idx, row in subject_means.iterrows():
#     row = row.to_dict()
#     subject = row['subject']
#     conn_mat = row['conn_mat']
#     plot_matrix(conn_mat, title=f"Mean connectivity matrix for {subject}")
#
# # compute mean across subjects
# group_mean = np.nanmean(np.stack(subject_means['conn_mat']), axis=0)
# has_nan = np.isnan(group_mean).any()  # does the matrix contains NaNs?
# num_nans = np.isnan(group_mean).sum()  # Count total number of NaNs
# print("Contains NaN values:", has_nan)
# print("Number of NaNs:", num_nans)


    ##############################################################################
    # Plotting
    ##############################################################################

    def plot_connectivity_matrix(conn_mat, atlas_labels, title, colorscale=[(0, 'white'), (1, 'red')]):
        """
        Plot an interactive connectivity matrix from a symmetric pandas DataFrame
        with MultiIndex rows/columns:
            outer index  -> 'label' (node)
            inner index  -> 'network_label' (network/group)
        Displays only network-level labels on axes, with detailed hover info.
        """

        # create dataframe
        conn_df = pd.DataFrame(data=conn_mat, columns=atlas_labels, index=atlas_labels)

        # sort by hemisphere, networks, indices
        conn_df = (conn_df.sort_index(level=['network_label', 'hemisphere', 'index'], axis=0).
                   sort_index(level=['network_label', 'hemisphere', 'index'], axis=1)
                   )

        # --- Helper: find network group runs (keeps original order) ---
        def get_network_groups(networks):
            """Return (labels, counts, boundaries, centers) for consecutive identical network labels."""
            networks = np.array(networks)
            change_points = np.where(networks[1:] != networks[:-1])[0] + 1
            counts = np.diff(np.concatenate(([0], change_points, [len(networks)])))
            labels = networks[np.concatenate(([0], change_points))]
            boundaries = np.cumsum(counts)
            centers = boundaries - counts / 2
            return labels.tolist(), counts, boundaries, centers

        n = conn_df.shape[0]

        # --- Extract MultiIndex levels ---
        row_labels, row_nets = conn_df.index.get_level_values("label"), conn_df.index.get_level_values("network_label")
        col_labels, col_nets = conn_df.columns.get_level_values("label"), conn_df.columns.get_level_values("network_label")

        # --- Compute network group info ---
        row_groups, _, row_bounds, row_centers = get_network_groups(row_nets)
        col_groups, _, col_bounds, col_centers = get_network_groups(col_nets)

        # --- Build hover text ---
        hover_text = [
            [
                f"{r_lab} ({r_net}) → {c_lab} ({c_net}): {val:.2f}"
                for (c_lab, c_net, val) in zip(col_labels, col_nets, row)
            ]
            for (r_lab, r_net, row) in zip(row_labels, row_nets, conn_df.values)
        ]

        # --- Create interactive heatmap ---
        fig = go.Figure(
            data=go.Heatmap(
                z=conn_df.values,
                text=hover_text,
                hoverinfo="text",
                colorscale=colorscale,
                colorbar=dict(title="Connectivity strength")
            )
        )

        # --- Add white separators between network blocks ---
        for b in col_bounds[:-1]:
            fig.add_shape(type="line", x0=b - 0.5, x1=b - 0.5, y0=-0.5, y1=n - 0.5,
                          line=dict(color="white", width=2))
        for b in row_bounds[:-1]:
            fig.add_shape(type="line", x0=-0.5, x1=n - 0.5, y0=b - 0.5, y1=b - 0.5,
                          line=dict(color="white", width=2))

        # --- Layout and axes ---
        fig.update_layout(
            title=title,
            xaxis=dict(
                title="To Network",
                tickmode="array",
                tickvals=col_centers,
                ticktext=col_groups,
                side="bottom"
            ),
            yaxis=dict(
                title="From Network",
                tickmode="array",
                tickvals=row_centers,
                ticktext=row_groups,
                autorange="reversed"
            ),
            width=850,
            height=850,
            template="plotly_white"
        )

        fig.show()
        return fig


    fig = plot_connectivity_matrix(conn_mat, atlas_labels,
                                   title='Functional connectivity matrix across subjects, sessions, tasks')
    fig.open_in_browser()
    fig.write_html('./conn_mat_func_mean.html')


